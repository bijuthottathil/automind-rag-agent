"""Context engineering: decide what goes into the model's window, in what order, within budget.

- Token budget: estimate offline (chars / 4); labs/01_tokens_and_effort.py measures the error
  against Anthropic's count_tokens.
- Dedup: drop near-duplicate chunks (same section, overlapping text).
- Ordering: models attend best to the start and end of long contexts ("lost in the middle"),
  so the strongest evidence goes first and the second strongest goes last.
- Layering: system rules > long-term memory > conversation summary > evidence > question.
"""
from dataclasses import dataclass

CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN)


def dedup(hits: list) -> list:
    seen: set[tuple[str, str]] = set()
    out = []
    for h in hits:
        key = (h.section_path, h.text[:200])
        if key not in seen:
            seen.add(key)
            out.append(h)
    return out


def edge_order(hits: list) -> list:
    """Best at the start, second best at the end, weakest in the middle."""
    ranked = sorted(hits, key=lambda h: h.score, reverse=True)
    front, back = ranked[0::2], ranked[1::2]
    return front + back[::-1]


def pack(hits: list, budget_tokens: int = 6000) -> list:
    """Keep the highest-scoring chunks that fit the budget, then order them for attention."""
    kept, used = [], 0
    for h in sorted(dedup(hits), key=lambda h: h.score, reverse=True):
        cost = estimate_tokens(h.section_path + h.text) + 20
        if used + cost > budget_tokens:
            continue
        kept.append(h)
        used += cost
    return edge_order(kept)


@dataclass
class ContextBlocks:
    memories: list[str]
    summary: str
    evidence: str
    question: str

    def render(self) -> str:
        parts = []
        if self.memories:
            parts.append("<user_context>\n" + "\n".join(f"- {m}" for m in self.memories)
                         + "\n</user_context>")
        if self.summary:
            parts.append(f"<conversation_summary>\n{self.summary}\n</conversation_summary>")
        parts.append(self.evidence)
        parts.append(f"Question: {self.question}")
        return "\n\n".join(parts)
