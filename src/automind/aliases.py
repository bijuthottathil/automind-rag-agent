"""Detect vehicle models and stock numbers mentioned in a question, for metadata filters."""
import re

MODEL_ALIASES = {
    "toyota_rav4": ["rav4", "rav 4", "rav-4"],
    "honda_crv": ["cr-v", "crv", "cr v"],
    "toyota_camry": ["camry"],
    "honda_civic": ["civic"],
    "ford_f150": ["f-150", "f150", "f 150"],
    "subaru_outback": ["outback"],
    "mazda_cx5": ["cx-5", "cx5", "cx 5"],
    "hyundai_tucson": ["tucson"],
}
STOCK_RX = re.compile(r"\bAC-\d{4}\b", re.I)


def models_in(text: str) -> list[str]:
    t = text.lower()
    return [k for k, names in MODEL_ALIASES.items()
            if any(re.search(rf"(?<![a-z0-9]){re.escape(n)}(?![a-z0-9])", t) for n in names)]


def stocks_in(text: str) -> list[str]:
    return sorted({m.upper() for m in STOCK_RX.findall(text)})
