"""Rewrite conversational questions into a standalone search query (Claude Haiku)."""
from anthropic import Anthropic

from automind.agentops import record_llm, span
from automind.config import get_settings
from automind.prompt_registry import system


def rewrite_query(question: str) -> str:
    s = get_settings()
    with span("rewrite_query", kind="llm", model=s.router_model):
        msg = Anthropic(api_key=s.anthropic_api_key or None).messages.create(
            model=s.router_model, max_tokens=256, system=system("rewrite"),
            output_config={"effort": s.router_effort},
            messages=[{"role": "user", "content": question}])
        record_llm(s.router_model, msg.usage.input_tokens, msg.usage.output_tokens)
    text = "".join(b.text for b in msg.content if b.type == "text").strip()
    return text or question
