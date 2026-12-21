"""AutoMind API.

POST /ask       fast RAG path, streams tokens over SSE, then citations
POST /agent     full LangGraph agent, streams each step over SSE
POST /query     full agent, one JSON response (UI, integrations, evals)
POST /feedback  thumbs up / down, linked to the run
GET  /prompts   pinned and available prompt versions (staff / admin: for testing old versions)
GET  /ops/...   AgentOps: run list, trace detail, KPI summary, SLO check (ops roles only)
GET  /metrics   Prometheus;  /healthz, /readyz for Kubernetes probes

Every question endpoint: authenticate (API key -> user and role) -> input guardrails (PII,
injection, moderation) -> answer cache -> agent or RAG -> output guardrails -> cache the answer.
The caller's role limits which documents retrieval can return (automind.access).

Testing old prompts: staff and admin may send `prompt_versions` ({"router": "v1"}) with a
question. That request alone answers with those versions, skips the answer cache both ways
(a cached answer came from the pinned versions), and its trace is labelled
"<app version>+test" with the versions used, so it can never pass for a release answer.
"""
import asyncio
import json
import logging
import time
import uuid
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Callable
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from langchain_core.messages import HumanMessage
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from automind import access, auth, prompt_registry, versioning
from automind import cache as answer_cache
from automind.access import Principal
from automind.agentops import span, start_run
from automind.agentops import store as trace_store
from automind.agentops.exporters import init_auto_instrumentation, mlflow_cache_trace
from automind.agentops.metrics import CACHE, FEEDBACK, GUARDRAIL
from automind.config import get_settings
from automind.db import connection
from automind.generation.answer import ABSTAIN, extract_citations, prepare_hits, stream_answer
from automind.generation.guards import Screened, screen_input, screen_output
from automind.generation.prompts import PROMPT_VERSION

logging.basicConfig(level=logging.INFO, format="%(message)s")
app = FastAPI(title="AutoMind AI", version="1.0.0")
_graph = None


@app.on_event("startup")
def _startup() -> None:
    enabled = init_auto_instrumentation()
    logging.getLogger("automind").info(json.dumps({"event": "startup", "exporters": enabled}))


def graph():
    global _graph
    if _graph is None:
        from automind.agents.graph import build_graph
        _graph = build_graph()
    return _graph


_hits: dict[str, deque] = defaultdict(deque)


def principal(request: Request) -> Principal:
    """The caller, from `Authorization: Bearer <key>` or `X-API-Key`. A presented key must be
    valid. Without one, the request is refused when AUTH_REQUIRED is on and otherwise runs as
    the default role (local development)."""
    header = request.headers.get("authorization", "")
    key = request.headers.get("x-api-key") or (header[7:] if header[:7].lower() == "bearer "
                                               else "")
    if key:
        p = auth.authenticate(key)
        if not p:
            raise HTTPException(401, "Invalid or revoked API key")
        return p
    s = get_settings()
    if s.auth_required:
        raise HTTPException(401, "API key required", headers={"WWW-Authenticate": "Bearer"})
    return Principal("anon", s.default_role)


Caller = Annotated[Principal, Depends(principal)]


def ops_principal(p: Caller) -> Principal:
    if not access.can_read_ops(p.role):
        raise HTTPException(403, "This role cannot read operational traces")
    return p


OpsCaller = Annotated[Principal, Depends(ops_principal)]


def check_rate(request: Request, p: Principal) -> None:
    """Per user when authenticated, per IP otherwise."""
    who = p.user_id if p.user_id != "anon" else (request.client.host if request.client
                                                  else "unknown")
    now, q = time.time(), _hits[who]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= get_settings().rate_limit_per_minute:
        raise HTTPException(429, "Too many requests")
    q.append(now)


def guard(stage: str, text: str) -> Screened:
    """Run the input or output guardrails as a traced step; count what they found."""
    with span(f"guard_{stage}", kind="guardrail") as sp:
        result = screen_input(text) if stage == "input" else screen_output(text)
        sp.set(reasons=result.reasons, blocked=bool(result.blocked))
    for r in result.reasons:
        GUARDRAIL.labels(stage, r.split(":")[0] if r.startswith("pii") else r).inc()
    if result.blocked:
        GUARDRAIL.labels(stage, "blocked").inc()
    return result


def cache_lookup(endpoint: str, question: str, p: Principal, cacheable: bool, run):
    """Look the question up in the answer cache; returns (scope, hit) and labels the run."""
    scope = answer_cache.scope(endpoint, p.role, run.app_version)
    if not cacheable:
        CACHE.labels(endpoint, "skip").inc()
        return scope, None
    t0 = time.perf_counter()
    with span("answer_cache", kind="cache") as sp:
        try:
            hit = answer_cache.lookup(scope, question)
        except Exception as e:  # noqa: BLE001 - the cache must never fail a request
            sp.set(error=f"{type(e).__name__}: {e}")
            hit = None
        sp.set(result=hit.kind if hit else "miss",
               similarity=round(hit.similarity, 4) if hit else None,
               cached_question=hit.cached_question if hit else None)
    CACHE.labels(endpoint, hit.kind if hit else "miss").inc()
    if hit:
        mlflow_cache_trace(endpoint=endpoint, question=question, user_id=p.user_id,
                           run_id=str(run.run_id), kind=hit.kind, similarity=hit.similarity,
                           cached_question=hit.cached_question, response=hit.response,
                           latency_ms=(time.perf_counter() - t0) * 1000)
    return scope, hit


def cache_store(scope: str, question: str, response: dict) -> None:
    try:
        answer_cache.store(scope, question, response)
    except Exception:  # noqa: BLE001 - best effort
        logging.getLogger("automind").exception("answer cache store failed")


def check_test_versions(versions: dict[str, str] | None, p: Principal) -> None:
    """Old prompt versions are for staff testing: refuse other roles and unknown versions."""
    if not versions:
        return
    if not access.can_read_ops(p.role):
        raise HTTPException(403, "This role cannot choose prompt versions")
    try:
        prompt_registry.validate(versions)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


def run_labels(versions: dict[str, str] | None) -> dict:
    """prompt_version and app_version for the trace; a test run says so in both."""
    if not versions:
        return {"prompt_version": PROMPT_VERSION, "app_version": versioning.version_name()}
    used = " ".join(f"{k}.{v}" for k, v in sorted(versions.items()))
    return {"prompt_version": f"test: {used}", "app_version": f"{versioning.version_name()}+test"}


def _new_thread(internal_thread_id: str) -> bool:
    """True when the conversation has no earlier turns (the UI sends a thread id up front)."""
    try:
        state = graph().get_state({"configurable": {"thread_id": internal_thread_id}})
        return not (state.values or {}).get("messages")
    except Exception:  # noqa: BLE001 - unsure = do not cache
        return False


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    doc_types: list[str] | None = None
    prompt_versions: dict[str, str] | None = None   # testing only: {"router": "v1"}


class AgentRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    thread_id: str | None = None   # short-term memory: reuse to continue a conversation
    user_id: str = "anon"          # long-term memory key; ignored when the caller has an API key
    prompt_versions: dict[str, str] | None = None   # testing only: {"router": "v1"}


class FeedbackRequest(BaseModel):
    run_id: str | None = None
    question: str
    answer: str
    rating: int = Field(ge=-1, le=1)
    comment: str | None = None


async def thread_stream(work: Callable[[Callable[[dict], None]], None]) -> AsyncIterator[dict]:
    """Run blocking work in one worker thread and stream what it emits. One thread per request
    keeps the AgentOps ContextVars intact across the whole run."""
    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue()

    def emit(ev: dict | None) -> None:
        loop.call_soon_threadsafe(q.put_nowait, ev)

    def runner() -> None:
        try:
            work(emit)
        except Exception as e:  # noqa: BLE001 - already recorded on the run
            emit({"event": "error", "data": json.dumps({"error": f"{type(e).__name__}: {e}"})})
        finally:
            emit(None)

    loop.run_in_executor(None, runner)
    while (ev := await q.get()) is not None:
        yield ev


def _ask_work(req: AskRequest, p: Principal):
    def work(emit):
        from automind.retrieval.hybrid import Filters
        from automind.retrieval.pipeline import filters_for, retrieve

        testing = bool(req.prompt_versions)
        with access.acting_as(p), prompt_registry.using_versions(req.prompt_versions), \
                start_run("ask", req.question, user_id=p.user_id,
                          **run_labels(req.prompt_versions)) as run:
            screened = guard("input", req.question)
            question = run.question = screened.text          # traces keep the redacted text
            if screened.blocked:
                run.route, run.status, run.answer = "guardrail", "refused", screened.blocked
                emit({"event": "meta", "data": json.dumps({"run_id": run.run_id})})
                emit({"event": "token", "data": screened.blocked})
                emit({"event": "done", "data": json.dumps({"abstained": True, "citations": [],
                                                           "blocked": True})})
            else:
                cache_scope = f"{req.doc_types}" if req.doc_types else ""
                scope, hit = cache_lookup("ask" + cache_scope, question, p, not testing, run)
                if hit:
                    run.route, run.answer = "cache", hit.response["answer"]
                    run.status = "abstained" if hit.response["abstained"] else "ok"
                    emit({"event": "meta", "data": json.dumps({"run_id": run.run_id,
                                                               "cache": hit.kind})})
                    emit({"event": "token", "data": run.answer})
                    emit({"event": "done", "data": json.dumps(
                        {"abstained": hit.response["abstained"],
                         "citations": hit.response["citations"], "cache": hit.kind})})
                else:
                    _ask_fresh(req, question, run, emit, None if testing else scope, Filters,
                               filters_for, retrieve)
        emit({"event": "trace", "data": json.dumps(run.summary())})
    return work


def _ask_fresh(req, question, run, emit, scope, Filters, filters_for, retrieve) -> None:  # noqa: N803
    run.route = "rag"
    f = Filters(doc_types=req.doc_types) if req.doc_types else filters_for(question)
    query, hits = retrieve(question, f)
    emit({"event": "meta", "data": json.dumps({"run_id": run.run_id, "query": query})})
    parts = []
    for delta in stream_answer(question, hits):
        parts.append(delta)
        emit({"event": "token", "data": delta})
    text = "".join(parts)
    abstained = text.strip() == ABSTAIN
    cites = [] if abstained else extract_citations(text, prepare_hits(hits))
    out = guard("output", text)
    if out.blocked or out.text != text:
        # Tokens already streamed: tell the client to replace them with the screened text
        text = out.blocked or out.text
        emit({"event": "replace", "data": text})
    run.answer, run.status = text, "refused" if out.blocked else (
        "abstained" if abstained else "ok")
    done = {"abstained": abstained, "citations": [c.__dict__ for c in cites]}
    emit({"event": "done", "data": json.dumps(done)})
    if scope is not None and not out.blocked:       # None: a prompt-version test, never cached
        cache_store(scope, question, {"answer": text, **done})


@app.post("/ask")
async def ask(req: AskRequest, request: Request, p: Caller):
    check_rate(request, p)
    check_test_versions(req.prompt_versions, p)
    return EventSourceResponse(thread_stream(_ask_work(req, p)))


def _run_agent(req: AgentRequest, p: Principal,
               emit: Callable[[dict], None] | None = None) -> dict:
    """Guardrails -> cache -> agent -> guardrails. An authenticated caller's user id replaces the
    one in the body, and thread ids are namespaced per user, so nobody can read another user's
    memories or conversation by guessing an id."""
    user_id = p.user_id if p.user_id != "anon" else req.user_id
    thread_id = req.thread_id or str(uuid.uuid4())
    with access.acting_as(p), prompt_registry.using_versions(req.prompt_versions), start_run(
            "agent", req.question, user_id=user_id, thread_id=thread_id,
            **run_labels(req.prompt_versions)) as run:
        if emit:
            emit({"event": "meta", "data": json.dumps({"run_id": run.run_id,
                                                       "thread_id": thread_id})})
        final = _agent_core(req, p, run, user_id, thread_id, emit)
    return _agent_result(run, thread_id, final, emit,    # after the run closes: full trace
                         req.prompt_versions)


def _agent_core(req: AgentRequest, p: Principal, run, user_id: str, thread_id: str,
                emit) -> dict:
    screened = guard("input", req.question)
    question = run.question = screened.text
    if screened.blocked:
        run.route, run.status, run.answer = "guardrail", "refused", screened.blocked
        return {"route": "guardrail"}
    # Only the first question of a conversation: follow-ups depend on the thread.
    # A prompt-version test never reads or writes the cache: its answers are not release answers.
    cacheable = not req.prompt_versions and _new_thread(f"{user_id}::{thread_id}")
    scope, hit = cache_lookup("agent", question, p, cacheable, run)
    if hit:
        run.route, run.answer = "cache", hit.response["answer"]
        run.intent, run.status = hit.response.get("intent"), hit.response.get("status", "ok")
        if emit:
            emit({"event": "step", "data": json.dumps({"node": "cache", "cache": hit.kind})})
        return {**hit.response, "cache": hit.kind}
    final: dict = {}
    for update in graph().stream(
            {"messages": [HumanMessage(question)], "user_id": user_id},
            {"configurable": {"thread_id": f"{user_id}::{thread_id}"},
             "recursion_limit": 40},
            stream_mode="updates"):
        for node, delta in update.items():
            delta = delta or {}
            final.update({k: v for k, v in delta.items() if k != "messages"})
            if emit:
                emit({"event": "step", "data": json.dumps({
                    "node": node, **{k: delta[k] for k in
                                     ("intent", "route", "tasks", "feedback", "stock_ids")
                                     if k in delta}})})
    out = guard("output", final.get("answer", ""))
    run.answer = out.blocked or out.text
    run.status = ("refused" if out.blocked or final.get("route") == "out_of_scope"
                  else "abstained" if final.get("abstained") else "ok")
    # Store only generic answers: the RAG and SQL paths never see the user's memories; the
    # agentic path does when any were recalled, which makes its answer personal.
    personal = bool(final.get("memories")) and final.get("route") not in ("rag", "sql")
    if cacheable and not personal and not out.blocked and run.status != "refused":
        cache_store(scope, question, {
            "answer": run.answer, "intent": final.get("intent"), "route": final.get("route"),
            "status": run.status, "citations": final.get("citations", []),
            "stock_ids": final.get("stock_ids", [])})
    return final


def _agent_result(run, thread_id: str, final: dict, emit,
                  versions: dict[str, str] | None = None) -> dict:
    result = {"run_id": run.run_id, "thread_id": thread_id, "answer": run.answer,
              "intent": final.get("intent", run.intent), "route": run.route or final.get("route"),
              "citations": final.get("citations", []), "stock_ids": final.get("stock_ids", []),
              **({"cache": final["cache"]} if "cache" in final else {}),
              "prompt_versions": versions or None,
              "app_version": run.app_version, "trace": run.summary()}
    if emit:
        emit({"event": "done", "data": json.dumps(result, default=str)})
    return result


@app.post("/agent")
async def agent(req: AgentRequest, request: Request, p: Caller):
    check_rate(request, p)
    check_test_versions(req.prompt_versions, p)
    return EventSourceResponse(thread_stream(lambda emit: _run_agent(req, p, emit)))


@app.post("/query")
async def query(req: AgentRequest, request: Request, p: Caller):
    check_rate(request, p)
    check_test_versions(req.prompt_versions, p)
    loop = asyncio.get_running_loop()
    try:
        return await loop.run_in_executor(None, _run_agent, req, p)
    except Exception as e:
        raise HTTPException(500, f"{type(e).__name__}: {e}") from e


@app.get("/prompts")
def prompts(p: OpsCaller) -> dict:
    """The versions the app answers with, and every version on disk, for testing."""
    have = prompt_registry.available()
    pinned = {k: v for k, v in versioning.prompt_versions().items() if k in have}
    return {"pinned": pinned, "available": have, "app_version": versioning.version_name()}


@app.post("/feedback")
def feedback(fb: FeedbackRequest, p: Caller):
    with connection() as conn:
        conn.execute("INSERT INTO feedback (run_id, question, answer, rating, comment) "
                     "VALUES (%s, %s, %s, %s, %s)",
                     (fb.run_id, fb.question, fb.answer, fb.rating, fb.comment))
        conn.commit()
    FEEDBACK.labels(str(fb.rating)).inc()
    return {"ok": True}


# ---------- AgentOps ----------

@app.get("/ops/runs")
def ops_runs(_: OpsCaller, limit: int = 50, status: str | None = None):
    return trace_store.list_runs(min(limit, 500), status)


@app.get("/ops/runs/{run_id}")
def ops_run(_: OpsCaller, run_id: str):
    run = trace_store.get_run(run_id)
    if not run:
        raise HTTPException(404, "run not found")
    return run


@app.get("/ops/summary")
def ops_summary(_: OpsCaller, window_minutes: int = 60):
    return trace_store.summary(window_minutes)


@app.get("/ops/slo")
def ops_slo(_: OpsCaller, window_minutes: int = 60):
    """Compare live KPIs with the SLOs in config; status is 'breach' if any objective fails."""
    s, k = get_settings(), trace_store.summary(window_minutes)["kpis"]
    checks = {
        "p95_latency_s": (float(k["p95_latency_ms"] or 0) / 1000, s.slo_p95_latency_s),
        "error_rate": (float(k["error_rate"] or 0), s.slo_error_rate),
        "cost_per_request_usd": (float(k["avg_cost_usd"] or 0), s.slo_cost_per_request_usd),
    }
    result = {name: {"value": round(v, 4), "objective": obj, "ok": v <= obj}
              for name, (v, obj) in checks.items()}
    return {"status": "ok" if all(c["ok"] for c in result.values()) else "breach",
            "requests": k["requests"], "checks": result}


@app.get("/metrics")
def prometheus_metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/readyz")
def readyz():
    with connection() as conn:
        conn.execute("SELECT 1")
    return {"status": "ready"}
