"""Toxicity and policy moderation for questions and answers.

MODERATION_PROVIDER=openai uses OpenAI's moderation endpoint (free with an OpenAI key; omni
models cover harassment, hate, self-harm, sexual content, violence and illicit activity).
Empty = off. Moderation failing (network, quota) never blocks a request: it is logged on the
trace and the request goes on.
"""
from dataclasses import dataclass, field
from functools import lru_cache

from automind.config import get_settings


@dataclass
class Verdict:
    flagged: bool
    categories: list[str] = field(default_factory=list)
    error: str | None = None


@lru_cache
def _openai():
    from openai import OpenAI

    s = get_settings()
    # OPENAI_BASE_URL set = through the gateway, which forwards /moderations (deploy/litellm)
    return OpenAI(api_key=s.openai_api_key or None, base_url=s.openai_base_url or None,
                  timeout=10)


def moderate(text: str) -> Verdict:
    s = get_settings()
    if not s.moderation_provider or not text.strip():
        return Verdict(False)
    if s.moderation_provider != "openai":
        return Verdict(False, error=f"unknown moderation provider {s.moderation_provider!r}")
    try:
        r = _openai().moderations.create(model=s.moderation_model, input=text).results[0]
    except Exception as e:  # noqa: BLE001 - fail open, but visibly
        return Verdict(False, error=f"{type(e).__name__}: {e}")
    cats = r.categories.model_dump(by_alias=True)
    return Verdict(r.flagged, sorted(k for k, v in cats.items() if v))
