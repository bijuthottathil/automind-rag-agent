"""FastAPI app: /ask streams tokens over SSE, then the citations."""
import json
import time
import uuid
from collections import defaultdict, deque
from collections.abc import Iterator

from fastapi import FastAPI, HTTPException, Request, Response
from langchain_core.messages import HumanMessage
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse
from starlette.concurrency import iterate_in_threadpool

from regrag import metrics
from regrag.agents.graph import build_graph
from regrag.db import connection
from regrag.generation.answer import ABSTAIN, extract_citations, prepare_hits, stream_answer
from regrag.generation.prompts import PROMPT_VERSION
from regrag.observability import langchain_callbacks, trace
from regrag.retrieval.pipeline import retrieve

app = FastAPI(title="RegRAG", version="0.2.0")
_graph = None


def graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph

RATE_LIMIT = 20  # requests per minute per IP
_hits: dict[str, deque] = defaultdict(deque)


def check_rate(ip: str) -> None:
    now, q = time.time(), _hits[ip]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        raise HTTPException(429, "Too many requests")
    q.append(now)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    sources: list[str] | None = None


class AgentRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    thread_id: str | None = None   # short-term memory: reuse to continue a conversation
    user_id: str = "anon"          # long-term memory key


class FeedbackRequest(BaseModel):
    trace_id: str | None = None
    question: str
    answer: str
    rating: int = Field(ge=-1, le=1)
    comment: str | None = None


def _events(req: AskRequest) -> Iterator[dict]:
    with trace("ask", input=req.question, metadata={"prompt_version": PROMPT_VERSION}) as t:
        t0 = time.perf_counter()
        query, hits = retrieve(req.question, req.sources)
        t.span(name="retrieve", input=query, output=[h.chunk_id for h in hits]).end()
        yield {"event": "meta", "data": json.dumps({"trace_id": t.id, "query": query})}

        parts = []
        for delta in stream_answer(req.question, hits):
            parts.append(delta)
            yield {"event": "token", "data": delta}
        text = "".join(parts)
        cites = [] if text.strip() == ABSTAIN else extract_citations(text, prepare_hits(hits))
        t.update(output=text, metadata={"latency_s": round(time.perf_counter() - t0, 3)})
        metrics.LATENCY.labels("ask").observe(time.perf_counter() - t0)
        if text.strip() == ABSTAIN:
            metrics.ABSTAINS.inc()
        yield {"event": "done", "data": json.dumps({
            "abstained": text.strip() == ABSTAIN,
            "citations": [c.__dict__ for c in cites]})}


@app.post("/ask")
async def ask(req: AskRequest, request: Request):
    check_rate(request.client.host if request.client else "unknown")
    metrics.REQUESTS.labels("ask", "rag").inc()
    return EventSourceResponse(iterate_in_threadpool(_events(req)))


def _agent_events(req: AgentRequest) -> Iterator[dict]:
    """Stream each agent step (route, plan, research, verify) so the UI can show progress."""
    thread_id = req.thread_id or str(uuid.uuid4())
    t0 = time.perf_counter()
    yield {"event": "meta", "data": json.dumps({"thread_id": thread_id})}
    final, route = "", "unknown"
    for update in graph().stream(
        {"messages": [HumanMessage(req.question)], "user_id": req.user_id},
        {"configurable": {"thread_id": thread_id}, "recursion_limit": 40,
         "callbacks": langchain_callbacks()},
        stream_mode="updates",
    ):
        for node, delta in update.items():
            delta = delta or {}
            route = delta.get("route", route)
            for f in delta.get("findings", []):
                for tool_name in f["tools_used"]:
                    metrics.TOOL_CALLS.labels(tool_name).inc()
            if node == "verifier" and delta.get("feedback"):
                metrics.VERIFY_FAILS.inc()
            final = delta.get("answer", final)
            yield {"event": "step", "data": json.dumps({
                "node": node,
                **{k: delta[k] for k in ("route", "tasks", "feedback") if k in delta}})}
    metrics.REQUESTS.labels("agent", route).inc()
    metrics.LATENCY.labels("agent").observe(time.perf_counter() - t0)
    yield {"event": "done", "data": json.dumps({"answer": final, "route": route})}


@app.post("/agent")
async def agent(req: AgentRequest, request: Request):
    check_rate(request.client.host if request.client else "unknown")
    return EventSourceResponse(iterate_in_threadpool(_agent_events(req)))


@app.get("/metrics")
def prometheus_metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/feedback")
def feedback(fb: FeedbackRequest):
    with connection() as conn:
        conn.execute("INSERT INTO feedback (trace_id, question, answer, rating, comment) "
                     "VALUES (%s, %s, %s, %s, %s)",
                     (fb.trace_id, fb.question, fb.answer, fb.rating, fb.comment))
        conn.commit()
    metrics.FEEDBACK.labels(str(fb.rating)).inc()
    return {"ok": True}


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/readyz")
def readyz():
    with connection() as conn:
        conn.execute("SELECT 1")
    return {"status": "ready"}
