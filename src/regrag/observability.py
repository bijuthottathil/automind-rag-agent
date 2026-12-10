"""Langfuse tracing. No-ops cleanly when keys are not set, so tests and CI run without it."""
from contextlib import contextmanager
from functools import lru_cache

from regrag.config import get_settings


@lru_cache
def langfuse():
    s = get_settings()
    if not (s.langfuse_public_key and s.langfuse_secret_key):
        return None
    from langfuse import Langfuse
    return Langfuse(public_key=s.langfuse_public_key, secret_key=s.langfuse_secret_key,
                    host=s.langfuse_host)


class _NullSpan:
    id = None

    def update(self, **_): ...
    def end(self, **_): ...
    def span(self, **_): return _NullSpan()
    def generation(self, **_): return _NullSpan()


@contextmanager
def trace(name: str, **kwargs):
    lf = langfuse()
    t = lf.trace(name=name, **kwargs) if lf else _NullSpan()
    try:
        yield t
    finally:
        if lf:
            lf.flush()


def langchain_callbacks() -> list:
    """Langfuse handler for LangChain/LangGraph runs: every node, LLM call and tool call
    becomes a span. Pass as config={"callbacks": langchain_callbacks()}."""
    if not langfuse():
        return []
    from langfuse.callback import CallbackHandler  # Langfuse v2 SDK

    s = get_settings()
    return [CallbackHandler(public_key=s.langfuse_public_key, secret_key=s.langfuse_secret_key,
                            host=s.langfuse_host)]
