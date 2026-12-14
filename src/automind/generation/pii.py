"""PII detection and redaction for questions and answers.

Pattern-based, no model: email addresses, phone numbers, US Social Security numbers and payment
card numbers (Luhn-checked, so stock numbers, VINs, prices and mileages do not match). The API
redacts before anything is traced, cached, logged or sent to a model. For names and addresses,
swap `find` for Microsoft Presidio's AnalyzerEngine; the callers only need (type, start, end).
"""
import re
from dataclasses import dataclass

PATTERNS = {
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"),
    # Separators required, so a price ("$27,450") or mileage ("26146") is never a phone number
    "PHONE": re.compile(r"(?<![\w$])(?:\+?1[\s.-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]\d{4}"
                        r"(?!\w)"),
    "SSN": re.compile(r"(?<!\d)(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?!\d)"),
    "CREDIT_CARD": re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)"),
}


@dataclass(frozen=True)
class Finding:
    type: str
    start: int
    end: int


def _luhn(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def find(text: str) -> list[Finding]:
    found: list[Finding] = []
    for kind, rx in PATTERNS.items():
        for m in rx.finditer(text):
            if kind == "CREDIT_CARD" and not _luhn(re.sub(r"\D", "", m.group())):
                continue
            if any(f.start < m.end() and m.start() < f.end for f in found):
                continue                                 # already covered by an earlier type
            found.append(Finding(kind, m.start(), m.end()))
    return sorted(found, key=lambda f: f.start)


def redact(text: str) -> tuple[str, list[str]]:
    """Replace each finding with [TYPE]. Returns the new text and the types found."""
    findings = find(text)
    for f in reversed(findings):
        text = f"{text[:f.start]}[{f.type}]{text[f.end:]}"
    return text, [f.type for f in findings]
