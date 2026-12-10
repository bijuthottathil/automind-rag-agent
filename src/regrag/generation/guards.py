"""Cheap guardrails applied before generation."""
import re

INJECTION_PATTERNS = [
    r"ignore (all|any|the) (previous|prior|above) instructions",
    r"you are now",
    r"system prompt",
    r"disregard .{0,30}instructions",
]
_rx = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)


def looks_like_injection(text: str) -> bool:
    return bool(_rx.search(text))


def strip_injected(hits):
    """Drop retrieved chunks that contain instruction-like text."""
    return [h for h in hits if not looks_like_injection(h.text)]
