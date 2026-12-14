"""Guardrails around every request.

Input (screen_input, before anything is traced, cached or sent to a model):
  PII        redact or block (generation/pii.py)
  injection  regex screen, plus an optional classifier model (INJECTION_MODEL)
  moderation toxicity / policy check (generation/moderation.py)
Retrieved text: strip_injected drops chunks with instruction-like text (a poisoned review).
Output (screen_output, before the answer leaves the API): PII redaction and moderation.
"""
import re
from dataclasses import dataclass, field
from functools import lru_cache

from automind.config import get_settings
from automind.generation import pii
from automind.generation.moderation import moderate

INJECTION_PATTERNS = [
    r"ignore (all|any|the) (previous|prior|above) instructions",
    r"you are now",
    r"system prompt",
    r"disregard .{0,30}instructions",
    r"(drop|delete|truncate|alter|update|insert)\s+(table|into|from)\b",
    r";\s*--",
]
_rx = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)

BLOCKED_PII = ("Please remove personal details (email, phone, SSN or card numbers) from your "
               "question and ask again.")
BLOCKED_INPUT = ("I can't help with that request. I can answer questions about AutoCorp's "
                 "vehicles, inventory, warranty and pricing policies, maintenance and reviews.")
BLOCKED_OUTPUT = "I can't share that answer. Please rephrase your question."


@lru_cache
def _classifier():
    from transformers import pipeline

    return pipeline("text-classification", model=get_settings().injection_model,
                    truncation=True, max_length=512)


@lru_cache(maxsize=512)   # the API screen and the router both ask about the same question
def injection_score(text: str) -> float:
    """Classifier probability that the text is a prompt injection; 0 when no model is set."""
    if not get_settings().injection_model:
        return 0.0
    r = _classifier()(text)[0]
    return r["score"] if r["label"].upper() in {"INJECTION", "JAILBREAK", "UNSAFE"} else (
        1 - r["score"])


def looks_like_injection(text: str, deep: bool = False) -> bool:
    """Regex screen; deep=True also runs the classifier (used for the user's question, not for
    every retrieved chunk, which would add a model call per chunk)."""
    if _rx.search(text):
        return True
    return deep and injection_score(text) >= get_settings().injection_threshold


def strip_injected(hits):
    """Drop retrieved chunks that contain instruction-like text (e.g. a poisoned review)."""
    return [h for h in hits if not looks_like_injection(h.text)]


@dataclass
class Screened:
    text: str                              # the question or answer to use (redacted if needed)
    blocked: str | None = None             # the reply to send instead, when blocked
    reasons: list[str] = field(default_factory=list)   # for the trace: pii:EMAIL, moderation:..


def screen_input(question: str) -> Screened:
    s, reasons = get_settings(), []
    if s.pii_action != "off":
        redacted, types = pii.redact(question)
        reasons += [f"pii:{t}" for t in types]
        if types and s.pii_action == "block":
            return Screened(redacted, BLOCKED_PII, reasons)
        question = redacted
    if looks_like_injection(question, deep=True):
        return Screened(question, BLOCKED_INPUT, [*reasons, "injection"])
    v = moderate(question)
    if v.error:
        reasons.append("moderation_error")
    if v.flagged:
        return Screened(question, BLOCKED_INPUT, [*reasons, *(f"moderation:{c}"
                                                              for c in v.categories)])
    return Screened(question, None, reasons)


def screen_output(answer: str) -> Screened:
    s, reasons = get_settings(), []
    if s.pii_action != "off":
        answer, types = pii.redact(answer)
        reasons += [f"pii:{t}" for t in types]
    v = moderate(answer)
    if v.error:
        reasons.append("moderation_error")
    if v.flagged:
        return Screened(answer, BLOCKED_OUTPUT, [*reasons, *(f"moderation:{c}"
                                                             for c in v.categories)])
    return Screened(answer, None, reasons)
