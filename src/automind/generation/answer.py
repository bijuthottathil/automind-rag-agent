"""Grounded answers with citations, or an honest abstention when evidence is weak."""
import re
from collections.abc import Iterator
from dataclasses import dataclass, field

from anthropic import Anthropic

from automind.agentops import record_llm, span
from automind.config import get_settings
from automind.context import pack
from automind.generation.guards import strip_injected
from automind.generation.prompts import answer_system, format_sources
from automind.retrieval.hybrid import Hit, cite_tag

ABSTAIN = "Not covered by the sources."
CITE_RX = re.compile(r"\[(\d+)\]")
FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass
class Citation:
    n: int
    source: str
    title: str
    section_path: str
    locator: str
    tag: str
    chunk_id: int


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    abstained: bool = False
    contexts: list[str] = field(default_factory=list)
    context_sources: list[str] = field(default_factory=list)


def evidence_is_strong(hits: list[Hit]) -> bool:
    s = get_settings()
    if not hits or hits[0].score < s.min_top_score:
        return False
    return sum(h.score >= s.min_top_score for h in hits) >= s.min_supporting_chunks


def extract_citations(text: str, hits: list[Hit]) -> list[Citation]:
    used = sorted({int(n) for n in CITE_RX.findall(text)})
    return [Citation(n, hits[n - 1].source, hits[n - 1].title, hits[n - 1].section_path,
                     hits[n - 1].locator, cite_tag(hits[n - 1]), hits[n - 1].chunk_id)
            for n in used if 1 <= n <= len(hits)]


def prepare_hits(hits: list[Hit]) -> list[Hit]:
    """Deterministic: the same hits always give the same numbering, so [n] maps back."""
    return pack(strip_injected(hits))


def _client() -> Anthropic:
    return Anthropic(api_key=get_settings().anthropic_api_key or None)


def stream_answer(question: str, hits: list[Hit]) -> Iterator[str]:
    """Yield text deltas. Callers collect the full text and call extract_citations."""
    if not evidence_is_strong(strip_injected(hits)):
        yield ABSTAIN
        return
    s = get_settings()
    hits = prepare_hits(hits)
    user = f"{format_sources(hits)}\n\nQuestion: {question}"
    if s.llm_provider != "anthropic":
        yield from _stream_langchain(user, len(hits))
        return
    # Prompt caching: a breakpoint on the static system prompt. Below the model's minimum
    # cacheable size (512 tokens on current models) it silently does nothing and costs nothing.
    system = [{"type": "text", "text": answer_system(),
               **({"cache_control": {"type": "ephemeral"}} if s.prompt_cache else {})}]
    kwargs = dict(model=s.generation_model, max_tokens=4096, system=system,
                  output_config={"effort": s.generation_effort},
                  messages=[{"role": "user",
                             "content": f"{format_sources(hits)}\n\nQuestion: {question}"}])
    with span("generate_answer", kind="llm", model=s.generation_model, sources=len(hits)):
        if s.use_refusal_fallback:
            stream_ctx = _client().beta.messages.stream(betas=[FALLBACK_BETA],
                                                        fallbacks="default", **kwargs)
        else:
            stream_ctx = _client().messages.stream(**kwargs)
        with stream_ctx as stream:
            yield from stream.text_stream
            final = stream.get_final_message()
        u = final.usage
        read, write = u.cache_read_input_tokens or 0, u.cache_creation_input_tokens or 0
        # Anthropic's input_tokens excludes cached tokens: pass the whole prompt
        record_llm(final.model, u.input_tokens + read + write, u.output_tokens,
                   cache_read=read, cache_write=write)
        if final.stop_reason == "refusal":
            yield "\n\nI can't help with that request."


def _stream_langchain(user: str, n_sources: int) -> Iterator[str]:
    """Same prompt through the LangChain chat model (OpenAI or Ollama). Usage is recorded by the
    model's callback when the stream ends."""
    from automind.agents.llm import chat
    from automind.config import model_for

    with span("generate_answer", kind="llm", model=model_for("generation"), sources=n_sources):
        for chunk in chat("generation").stream([("system", answer_system()), ("user", user)]):
            if chunk.content:
                yield chunk.content


def answer(question: str, hits: list[Hit]) -> Answer:
    text = "".join(stream_answer(question, hits))
    if text.strip() == ABSTAIN:
        return Answer(text=ABSTAIN, abstained=True, contexts=[h.text for h in hits],
                      context_sources=[h.source for h in hits])
    prepared = prepare_hits(hits)
    return Answer(text=text, citations=extract_citations(text, prepared),
                  contexts=[h.text for h in prepared],
                  context_sources=[h.source for h in prepared])
