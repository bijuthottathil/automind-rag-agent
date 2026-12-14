"""Execution tracing for every request: one Run per question, one Span per step.

    with start_run("agent", question, user_id=...) as run:      # API layer
        with span("router", kind="node"):                       # node, tool, SQL, retrieval
            ...
            record_llm(model, input_tokens, output_tokens)      # token + cost accounting

Spans nest through a ContextVar. LangGraph copies the context into its worker threads, so the
parallel researchers attach their spans to the same Run (appends are guarded by a lock).
When a Run ends it is pushed to Prometheus, the Postgres trace store and any configured
exporter (AgentOps, Langfuse, MLflow, JSON logs). Tracing never breaks a request: exporter
failures are logged and swallowed.
"""
from __future__ import annotations

import logging
import threading
import time
import traceback
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import wraps
from typing import Any

from automind.config import cost_usd

RETRIEVAL_KINDS = ("retrieval", "sql")
log = logging.getLogger("automind.agentops")


@dataclass
class Span:
    name: str
    kind: str
    run_id: str
    parent_id: str | None = None
    span_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    latency_ms: float = 0.0
    status: str = "ok"
    error: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    attributes: dict[str, Any] = field(default_factory=dict)
    _t0: float = field(default_factory=time.perf_counter, repr=False)

    def set(self, **attrs: Any) -> None:
        self.attributes.update(attrs)


@dataclass
class Run:
    endpoint: str
    question: str
    user_id: str | None = None
    thread_id: str | None = None
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    ended_at: datetime | None = None
    intent: str | None = None
    route: str | None = None
    status: str = "ok"
    error: str | None = None
    answer: str | None = None
    prompt_version: str | None = None
    app_version: str | None = None            # versioning.version_name(): the configuration
    latency_ms: float = 0.0
    llm_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    spans: list[Span] = field(default_factory=list)
    _t0: float = field(default_factory=time.perf_counter, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def retrieval_ms(self) -> float:
        return sum(s.latency_ms for s in self.spans if s.kind in RETRIEVAL_KINDS)

    def add_span(self, s: Span) -> None:
        with self._lock:
            self.spans.append(s)
            if s.kind == "tool":
                self.tool_calls += 1

    def add_usage(self, model: str, input_tokens: int, output_tokens: int, cache_read: int = 0,
                  cache_write: int = 0) -> float:
        cost = cost_usd(model, input_tokens, output_tokens, cache_read, cache_write)
        with self._lock:
            self.llm_calls += 1
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
            self.cost_usd += cost
        return cost

    def summary(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "endpoint": self.endpoint, "intent": self.intent,
                "route": self.route, "status": self.status, "error": self.error,
                "app_version": self.app_version,
                "latency_ms": round(self.latency_ms, 1),
                "retrieval_ms": round(self.retrieval_ms, 1), "llm_calls": self.llm_calls,
                "tool_calls": self.tool_calls, "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens, "cost_usd": round(self.cost_usd, 6)}


_run: ContextVar[Run | None] = ContextVar("automind_run", default=None)
_span: ContextVar[Span | None] = ContextVar("automind_span", default=None)


def current_run() -> Run | None:
    return _run.get()


def current_span() -> Span | None:
    return _span.get()


def _err(e: BaseException) -> str:
    return f"{type(e).__name__}: {e}"[:500]


@contextmanager
def start_run(endpoint: str, question: str, **kw: Any) -> Iterator[Run]:
    from automind.agentops import exporters, metrics

    run = Run(endpoint=endpoint, question=question, **kw)
    token = _run.set(run)
    metrics.INFLIGHT.inc()
    try:
        yield run
    except BaseException as e:
        run.status, run.error = "error", _err(e)
        log.error("run %s failed\n%s", run.run_id, traceback.format_exc(limit=8))
        raise
    finally:
        run.latency_ms = (time.perf_counter() - run._t0) * 1000
        run.ended_at = datetime.now(UTC)
        metrics.INFLIGHT.dec()
        _run.reset(token)
        metrics.observe_run(run)
        exporters.export(run)


@contextmanager
def span(name: str, kind: str = "node", **attrs: Any) -> Iterator[Span]:
    """Time a step. Works with or without an active Run (then it only feeds Prometheus)."""
    from automind.agentops import metrics

    run, parent = _run.get(), _span.get()
    s = Span(name=name, kind=kind, run_id=run.run_id if run else "",
             parent_id=parent.span_id if parent else None, attributes=dict(attrs))
    token = _span.set(s)
    try:
        yield s
    except BaseException as e:
        s.status, s.error = "error", _err(e)
        raise
    finally:
        s.latency_ms = (time.perf_counter() - s._t0) * 1000
        _span.reset(token)
        if run:
            run.add_span(s)
        metrics.observe_span(s)


def traced(name: str | None = None, kind: str = "node") -> Callable:
    """Decorator form of span()."""
    def deco(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            with span(name or fn.__name__, kind=kind):
                return fn(*args, **kwargs)
        return wrapper
    return deco


def record_llm(model: str, input_tokens: int, output_tokens: int, cache_read: int = 0,
               cache_write: int = 0) -> None:
    """Attribute one model call's tokens and cost to the current span and run. input_tokens is
    the whole prompt, cached parts included; cache_read / cache_write say how much of it."""
    from automind.agentops import metrics

    input_tokens, output_tokens = int(input_tokens or 0), int(output_tokens or 0)
    cache_read, cache_write = int(cache_read or 0), int(cache_write or 0)
    run, s = _run.get(), _span.get()
    cost = run.add_usage(model, input_tokens, output_tokens, cache_read, cache_write) if run \
        else cost_usd(model, input_tokens, output_tokens, cache_read, cache_write)
    if cache_read:
        metrics.TOKENS.labels(model, "cache_read").inc(cache_read)
    if cache_write:
        metrics.TOKENS.labels(model, "cache_write").inc(cache_write)
    if s:
        s.input_tokens += input_tokens
        s.output_tokens += output_tokens
        s.cost_usd += cost
    metrics.observe_llm(model, input_tokens, output_tokens, cost)
