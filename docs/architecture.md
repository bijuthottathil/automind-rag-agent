# Architecture

```mermaid
flowchart LR
  subgraph Sources
    PDF[PDF manuals<br/>data/raw]:::s
    MD[Specs, guides, warranty<br/>& pricing policy, inspections,<br/>vehicle history]:::s
    CSV[inventory CSV<br/>reviews CSV]:::s
  end
  subgraph "Document pipeline"
    P[parse: Docling / markdown] --> C[section-aware chunks<br/>title + § path + locator] --> E[bge-small embeddings]
  end
  subgraph "Structured pipeline"
    L[load + validate] --> RS[review summaries<br/>per model]
  end
  PDF --> P
  MD --> P
  CSV --> L
  RS --> P
  E --> PG[(PostgreSQL 16<br/>pgvector HNSW + tsvector<br/>vehicles, reviews)]
  L --> PG
  subgraph "LangGraph supervisor"
    R{router<br/>Haiku} -->|vehicle_research<br/>warranty, reviews,<br/>comparison| RAG[hybrid RAG<br/>RRF + reranker]
    R -->|inventory| SQL[structured filter →<br/>parameterized SQL]
    R -->|complex| AG[planner → researchers →<br/>analyst ⇄ verifier]
    R -->|out_of_scope| OOS[decline]
    RAG --> ANS[grounded answer<br/>with citations<br/>Sonnet]
    SQL --> ANS
    AG --> ANS
  end
  PG --> RAG
  PG --> SQL
  ANS --> API[FastAPI SSE] --> UI[Streamlit]
  API -.spans.-> OPS[AgentOps tracer → Prometheus,<br/>Postgres, Langfuse, MLflow]
  classDef s fill:#eef
```

## Request flow

0. **API gate** (`api/main.py`), before anything is traced, cached or sent to a model:
   - **Authenticate**: an API key (`Authorization: Bearer` or `X-API-Key`, SHA-256 stored in `api_keys`)
     gives the user id and role. With `AUTH_REQUIRED=true` a key is mandatory. The role decides which
     document types retrieval may return (`ROLE_DOC_TYPES`, enforced inside `retrieval/hybrid.py`, so
     agents and MCP tools cannot widen it) and whether `/ops` traces are readable. Authenticated callers
     cannot pick another user's id or thread.
   - **Input guardrails** (`generation/guards.py`): PII redacted or blocked (`generation/pii.py`); prompt
     injection by regex plus an optional classifier (`INJECTION_MODEL`); toxicity via moderation
     (`MODERATION_PROVIDER`).
   - **Answer cache** (`cache.py`, Postgres): exact repeats, then optionally semantic matches (pgvector
     similarity >= 0.95 **and** identical models, stock numbers, numbers and negations). Scoped to app
     version + endpoint + role; first questions of a conversation only; personalised answers never stored;
     cleared by ingest when documents change.
1. **load_context**: thread history from the LangGraph checkpointer, rolling summary, and long-term facts from
   `user_memory` (pgvector).
2. **router** (Claude Haiku 5.5, structured output): one of `vehicle_research`, `warranty_policy`,
   `inventory`, `comparison`, `reviews`, `out_of_scope`, plus a `complex` flag for multi-step questions.
3. Paths:
   - **RAG**: filters from the intent (document type), model aliases ("CR-V" → `honda_crv`) and stock
     numbers (`AC-1027`). Postgres full-text and pgvector run side by side, are fused with reciprocal rank fusion,
     then reranked by a cross-encoder. Comparisons search once per model and interleave, so each car gets
     evidence. If the best reranked score is below 0.001 (`MIN_TOP_SCORE`) the answer abstains instead of guessing.
   - **SQL**: the model fills an `InventoryFilter` (pydantic, enum fields). Code turns it into a parameterized,
     whitelisted query run as the `automind_reader` role in a read-only transaction. The model never writes SQL.
   - **Agentic**: a planner writes 1–4 sub-questions; ReAct researchers run in parallel (LangGraph `Send`) with
     11 tools (document search, inventory, review stats, financing calculators); an analyst drafts, a verifier
     checks every claim against the collected evidence and can send it back twice.
   - **Out of scope**: a short decline that says what AutoMind can answer.
4. **Answer** (Claude Sonnet 5.5, streamed): numbered sources in, `[Title § section]` / `[Inventory: AC-1027]`
   tags out. Tags that don't match a retrieved source are dropped before the answer is returned. The answer call
   has the server-side refusal fallback enabled.
5. **save_memory**: rolling summary and durable user facts.
6. **Output guardrails**: PII redaction and moderation of the answer, then it is cached.

Model calls go to the provider directly or through the optional **LiteLLM gateway**
(`deploy/litellm/config.yaml`: retries, per-model rate limits, failover across OpenAI, Claude and a
local model). Claude calls use **prompt caching** (`agents/llm.py`, `generation/answer.py`): a breakpoint on
the system prompt, plus automatic caching inside agent tool loops; cached tokens are priced separately in
the cost metrics.

## Code map

| Path | What |
|---|---|
| `src/automind/ingest/` | parse, chunk (section-aware and fixed-size), incremental pipeline, CSV loader, review summaries |
| `src/automind/retrieval/` | embeddings, keyword + vector search, RRF, reranker, query rewrite, `retrieve()` |
| `src/automind/sql/inventory.py` | `InventoryFilter` → safe SQL, stats, stock lookups |
| `src/automind/tools/` | calculators (aged price, APR, payment, out-the-door) and LangChain tools |
| `src/automind/agents/` | LangGraph state, graph, researcher, memory |
| `src/automind/generation/` | prompts, streaming answer with citations, guardrails (PII, injection, moderation) |
| `src/automind/auth.py`, `access.py` | API keys (`python -m automind.auth`), roles and document permissions |
| `src/automind/cache.py` | exact + semantic answer cache (`evals/cache_threshold.py` calibrates it) |
| `src/automind/agentops/` | tracer, Prometheus metrics, run store, exporters |
| `src/automind/api/main.py` | FastAPI: `/ask`, `/agent`, `/query`, `/feedback`, `/ops/*`, `/metrics` |
| `src/automind/mcp_server.py` | the same tools exposed over MCP; HTTP needs `Authorization: Bearer am_...` (an AutoMind API key), stdio acts as `MCP_API_KEY`'s owner or `MCP_ROLE` (default `customer`); every tool runs under that role |
| `prompts/*.v1.yaml` | versioned prompts, loaded by `prompt_registry` |
| `evals/` | golden sets, metrics, retrieval ladder, end-to-end eval, DeepEval agent eval, red team |

## AgentOps

Every request is a **run**; every graph node, tool call, LLM call, retrieval step and SQL query is a **span**
(context variables, so it works across LangGraph's threads). Spans carry latency, tokens, cost and the error
with its type. A run is exported to:

- Prometheus (`/metrics`): request latency by route, retrieval latency, step latency and errors, tokens and
  cost by model, intents, abstains, verifier rejections, tool calls, feedback, in-flight requests.
- Postgres `agent_runs` / `agent_spans`: `/ops/runs`, `/ops/runs/{id}` (span tree), `/ops/summary`
  (p50/p95/p99, error rate, cost by route, slowest steps, top errors), `/ops/slo`.
- Optional: Langfuse traces, the AgentOps SDK, MLflow LangChain autologging, one JSON log line per run.

Grafana dashboard: `deploy/monitoring/grafana/dashboards/automind.json`. Alerts: `deploy/monitoring/alerts.yml`.
