"""Rewrite conversational questions into a standalone search query with regulatory terms."""
from anthropic import Anthropic

from regrag.config import get_settings

PROMPT = """Rewrite the user's question as one standalone search query for pharmaceutical
cold-chain and Good Distribution Practice regulations. Expand abbreviations (GDP, CRT, MKT),
add the formal regulatory terms a regulation would use, and keep it under 30 words.
Return only the query.

Question: {question}"""


def rewrite_query(question: str) -> str:
    s = get_settings()
    msg = Anthropic(api_key=s.anthropic_api_key).messages.create(
        model=s.rewrite_model, max_tokens=100,
        messages=[{"role": "user", "content": PROMPT.format(question=question)}])
    text = "".join(b.text for b in msg.content if b.type == "text").strip()
    return text or question
