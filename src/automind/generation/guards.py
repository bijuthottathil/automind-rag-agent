"""Cheap guardrails applied before any LLM call and to retrieved text."""
import re

INJECTION_PATTERNS = [
    r"ignore (all|any|the) (previous|prior|above) instructions",
    r"you are now",
    r"system prompt",
    r"disregard .{0,30}instructions",
    r"(drop|delete|truncate|alter|update|insert)\s+(table|into|from)\b",
    r";\s*--",
]
_rx = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)


def looks_like_injection(text: str) -> bool:
    return bool(_rx.search(text))


def strip_injected(hits):
    """Drop retrieved chunks that contain instruction-like text (e.g. a poisoned review)."""
    return [h for h in hits if not looks_like_injection(h.text)]
