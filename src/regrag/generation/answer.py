"""Answer with citations, or abstain when the evidence is weak."""
import re
from collections.abc import Iterator
from dataclasses import dataclass, field

from anthropic import Anthropic

from regrag.config import get_settings
from regrag.context import pack
from regrag.generation.guards import strip_injected
from regrag.generation.prompts import SYSTEM, format_sources
from regrag.retrieval.hybrid import Hit

ABSTAIN = "Not covered by the sources."
CITE_RX = re.compile(r"\[(\d+)\]")


@dataclass
class Citation:
    n: int
    source: str
    section_path: str
    page_start: int
    page_end: int


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    abstained: bool = False


def evidence_is_strong(hits: list[Hit]) -> bool:
    s = get_settings()
    if not hits or hits[0].score < s.min_top_score:
        return False
    return sum(h.score >= s.min_top_score for h in hits) >= s.min_supporting_chunks


def extract_citations(text: str, hits: list[Hit]) -> list[Citation]:
    used = sorted({int(n) for n in CITE_RX.findall(text)})
    return [Citation(n, hits[n - 1].source, hits[n - 1].section_path,
                     hits[n - 1].page_start, hits[n - 1].page_end)
            for n in used if 1 <= n <= len(hits)]


def prepare_hits(hits: list[Hit]) -> list[Hit]:
    """Deterministic: the same hits always give the same numbering, so [n] maps back."""
    return pack(strip_injected(hits))


def stream_answer(question: str, hits: list[Hit]) -> Iterator[str]:
    """Yield text deltas. Callers collect the full text and call extract_citations."""
    if not evidence_is_strong(strip_injected(hits)):
        yield ABSTAIN
        return
    hits = prepare_hits(hits)
    s = get_settings()
    client = Anthropic(api_key=s.anthropic_api_key)
    with client.messages.stream(
        model=s.generation_model,
        max_tokens=1024,
        system=SYSTEM,
        messages=[{"role": "user", "content":
                   f"{format_sources(hits)}\n\nQuestion: {question}"}],
    ) as stream:
        yield from stream.text_stream


def answer(question: str, hits: list[Hit]) -> Answer:
    text = "".join(stream_answer(question, hits))
    if text.strip() == ABSTAIN:
        return Answer(text=ABSTAIN, abstained=True)
    return Answer(text=text, citations=extract_citations(text, prepare_hits(hits)))
