"""AutoMind API.

POST /ask       fast RAG path, streams tokens over SSE, then citations
POST /agent     full LangGraph agent, streams each step over SSE
POST /query     full agent, one JSON response (UI, integrations, evals)
POST /feedback  thumbs up / down, linked to the run
GET  /ops/...   AgentOps: run list, trace detail, KPI summary, SLO check
GET  /metrics   Prometheus;  /healthz, /readyz for Kubernetes probes
"""
import asyncio
import json
import logging
import time
import uuid
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Callable

from fastapi import FastAPI, HTTPException, Request, Response
from langchain_core.messages import HumanMessage
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from automind import versioning
from automind.agentops import start_run
from automind.agentops import store as trace_store
from automind.agentops.exporters import init_auto_instrumentation
from automind.agentops.metrics import FEEDBACK
from automind.config import get_settings
from automind.db import connection
from automind.generation.answer import ABSTAIN, extract_citations, prepare_hits, stream_answer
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


RATE_LIMIT = 30  # requests per minute per client
_hits: dict[str, deque] = defaultdict(deque)


def check_rate(request: Request) -> None:
    ip = request.client.host if request.client else "unknown"
    now, q = time.time(), _hits[ip]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        raise HTTPException(429, "Too many requests")
    q.append(now)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    doc_types: list[str] | None = None


class AgentRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    thread_id: str | None = None   # short-term memory: reuse to continue a conversation
    user_id: str = "anon"          # long-term memory key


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


def _ask_work(req: AskRequest):
    def work(emit):
        from automind.retrieval.hybrid import Filters
        from automind.retrieval.pipeline import filters_for, retrieve

        with start_run("ask", req.question, prompt_version=PROMPT_VERSION,
                       app_version=versioning.version_name()) as run:
            run.route = "rag"
            f = Filters(doc_types=req.doc_types) if req.doc_types else filters_for(req.question)
            query, hits = retrieve(req.question, f)
            emit({"event": "meta", "data": json.dumps({"run_id": run.run_id, "query": query})})
            parts = []
            for delta in stream_answer(req.question, hits):
                parts.append(delta)
                emit({"event": "token", "data": delta})
            text = "".join(parts)
            abstained = text.strip() == ABSTAIN
            cites = [] if abstained else extract_citations(text, prepare_hits(hits))
            run.answer, run.status = text, "abstained" if abstained else "ok"
            emit({"event": "done", "data": json.dumps(
                {"abstained": abstained, "citations": [c.__dict__ for c in cites]})})
        emit({"event": "trace", "data": json.dumps(run.summary())})
    return work


@app.post("/ask")
async def ask(req: AskRequest, request: Request):
    check_rate(request)
    return EventSourceResponse(thread_stream(_ask_work(req)))


def _run_agent(req: AgentRequest, emit: Callable[[dict], None] | None = None) -> dict:
    thread_id = req.thread_id or str(uuid.uuid4())
    final: dict = {}
    with start_run("agent", req.question, user_id=req.user_id, thread_id=thread_id,
                   prompt_version=PROMPT_VERSION, app_version=versioning.version_name()) as run:
        if emit:
            emit({"event": "meta", "data": json.dumps({"run_id": run.run_id,
                                                       "thread_id": thread_id})})
        for update in graph().stream(
                {"messages": [HumanMessage(req.question)], "user_id": req.user_id},
                {"configurable": {"thread_id": thread_id}, "recursion_limit": 40},
                stream_mode="updates"):
            for node, delta in update.items():
                delta = delta or {}
                final.update({k: v for k, v in delta.items() if k != "messages"})
                if emit:
                    emit({"event": "step", "data": json.dumps({
                        "node": node, **{k: delta[k] for k in
                                         ("intent", "route", "tasks", "feedback", "stock_ids")
                                         if k in delta}})})
        run.answer = final.get("answer", "")
        run.status = ("refused" if final.get("route") == "out_of_scope"
                      else "abstained" if final.get("abstained") else "ok")
    result = {"run_id": run.run_id, "thread_id": thread_id, "answer": run.answer,
              "intent": final.get("intent"), "route": final.get("route"),
              "citations": final.get("citations", []), "stock_ids": final.get("stock_ids", []),
              "trace": run.summary()}
    if emit:
        emit({"event": "done", "data": json.dumps(result, default=str)})
    return result


@app.post("/agent")
async def agent(req: AgentRequest, request: Request):
    check_rate(request)
    return EventSourceResponse(thread_stream(lambda emit: _run_agent(req, emit)))


@app.post("/query")
async def query(req: AgentRequest, request: Request):
    check_rate(request)
    loop = asyncio.get_running_loop()
    try:
        return await loop.run_in_executor(None, _run_agent, req)
    except Exception as e:
        raise HTTPException(500, f"{type(e).__name__}: {e}") from e


@app.post("/feedback")
def feedback(fb: FeedbackRequest):
    with connection() as conn:
        conn.execute("INSERT INTO feedback (run_id, question, answer, rating, comment) "
                     "VALUES (%s, %s, %s, %s, %s)",
                     (fb.run_id, fb.question, fb.answer, fb.rating, fb.comment))
        conn.commit()
    FEEDBACK.labels(str(fb.rating)).inc()
    return {"ok": True}


# ---------- AgentOps ----------

@app.get("/ops/runs")
def ops_runs(limit: int = 50, status: str | None = None):
    return trace_store.list_runs(min(limit, 500), status)


@app.get("/ops/runs/{run_id}")
def ops_run(run_id: str):
    run = trace_store.get_run(run_id)
    if not run:
        raise HTTPException(404, "run not found")
    return run


@app.get("/ops/summary")
def ops_summary(window_minutes: int = 60):
    return trace_store.summary(window_minutes)


@app.get("/ops/slo")
def ops_slo(window_minutes: int = 60):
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
