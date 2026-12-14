# AutoMind AI

An automotive intelligence assistant for a used-car dealership (autocorp.ai). It answers customer and staff
questions from manuals, warranty and pricing policies, inspection reports, vehicle histories, reviews and live
inventory. Every answer is grounded in its sources, carries citations, and says so when a question is out of scope.

Hybrid RAG + SQL on PostgreSQL/pgvector, orchestrated with LangGraph, on Claude. Evaluated against a 125-question
golden set with MLflow, monitored with AgentOps tracing, and deployed with FastAPI, Streamlit, Docker and AWS EKS.

> All dealership data in `data/` is **synthetic** (fixed seed, `scripts/make_synthetic_data.py`). Vehicle specs are
> illustrative, not manufacturer figures. Drop real PDF manuals into `data/raw/` and list them in `data/sources.yaml`.

## What it answers

| Category | Example | Path |
|---|---|---|
| Vehicle research | "What's the towing capacity of the 2022 RAV4?" · "Any open safety items on AC-1015?" | RAG: specs, manuals, inspections, history |
| Warranty | "Is a transmission failure at 80k miles covered on a Certified car?" | RAG: warranty and pricing policy |
| Inventory | "AWD SUVs under $30k with under 40k miles" | SQL: structured filter → safe query |
| Comparisons | "CR-V vs RAV4 for reliability and cargo space" | RAG, one search per model |
| Customer reviews | "What do owners complain about most on the Tucson?" | RAG: review summaries + reviews |
| Multi-step | "Cheapest AWD SUV with no transmission complaints, and the payment at 720 credit over 60 months" | Agent: planner → tools → verifier |
| Out of scope | "Write me a poem" · "What's the weather?" | Polite decline |

## Architecture

```mermaid
flowchart LR
  S[PDFs, policies, specs,<br/>inspections, history] --> D[chunk + embed] --> PG[(Postgres<br/>pgvector + full-text<br/>+ inventory)]
  C[inventory + reviews CSV] --> PG
  Q[question] --> R{router}
  R -->|research, warranty,<br/>reviews, comparison| RAG[hybrid search → RRF → reranker]
  R -->|inventory| SQL[typed filter → SQL]
  R -->|complex| AG[planner → researchers → analyst ⇄ verifier]
  R -->|out of scope| X[decline]
  PG --> RAG & SQL
  RAG & SQL & AG --> A[answer + citations] --> API[FastAPI SSE] --> UI[Streamlit]
```

Details: [docs/architecture.md](docs/architecture.md). Decisions: [docs/decisions](docs/decisions).

## Quick start

```bash
pip install -e ".[ml,ui,eval,ops,dev]"
cp .env.example .env              # credentials: `ant auth login`, or set ANTHROPIC_API_KEY
make up                            # Postgres 16 + pgvector on :5433
export DATABASE_URL=postgresql://automind:automind@localhost:5433/automind
psql "$DATABASE_URL" -f db/schema.sql
make ingest                        # inventory, reviews, review summaries, documents (+ naive chunks for the baseline)
make baseline                      # the naive RAG scorecard: it FAILS the gates
make improve STEP=1                # ... then STEP=2 ... STEP=6: watch it pass
make api                           # http://localhost:8000/docs
make ui                            # http://localhost:8501 (chat + AgentOps page)
```

Or the full stack: `docker compose up` (db, ingest, api, ui, mcp, mlflow, prometheus, grafana).

## Evaluation: start bad, then improve

`make baseline` scores a deliberately naive system (600-character chunks, one embedding search, top 4, no
filters). Each `make improve STEP=n` adds one change and prints the scorecard: PASS/FAIL per gate, the change
since the last run, recall per category, and the worst questions with what was actually retrieved.

| Step | precision | recall | hit@5 | worst category recall | MRR | gates |
|---|---|---|---|---|---|---|
| 0 naive baseline | 0.780 | 0.701 | 0.717 | 0.000 | 0.667 | FAIL |
| 1 + full-text search, RRF | 0.773 | 0.701 | 0.728 | 0.000 | 0.672 | FAIL |
| 2 + section-aware chunks | 0.849 | 0.796 | 0.804 | 0.000 | 0.743 | FAIL |
| 3 + metadata filters | 0.896 | 0.897 | 0.913 | 0.000 | 0.805 | FAIL |
| 4 + review summaries (data fix) | 0.968 | 0.978 | 1.000 | 0.875 | 0.887 | pass |
| 5 + per-model retrieval | 0.964 | 0.986 | 1.000 | 0.950 | 0.880 | pass |
| 6 + cross-encoder reranker | **0.928** | **0.997** | **1.000** | **0.975** | **0.976** | pass |

92 retrieval questions; inventory SQL filter F1 1.0 on 18. The full story, including why hybrid search didn't help
here and why step 3 still fails: [docs/evaluation.md](docs/evaluation.md).

**Golden set** (`evals/golden.jsonl`, 125 items): question, expected answer, expected sources, expected contexts
(verbatim passages), expected citations, and for inventory the expected filter and stock numbers. Plus 15
multi-step agent questions and 8 red-team prompts.

**Metrics:** context precision, context recall, hit@5, MRR, faithfulness, answer relevancy, answer correctness
(Claude judge), citation accuracy, SQL F1, abstention accuracy, latency p50/p95, retrieval latency, tokens and
cost per request, error rate. Gates in `evals/thresholds.yaml`; everything logged to MLflow.

| Command | Needs Claude | What |
|---|---|---|
| `make baseline`, `make improve STEP=n`, `make ladder` | no | retrieval ladder and scorecards |
| `make eval` | yes | end-to-end agent on 30 questions: judge, citations, latency, cost |
| `make agent-eval` | yes | DeepEval on the multi-step set |
| `make redteam` | yes | prompt and SQL injection attempts |

## Topics covered

The original project's 17 topic areas, and where each one lives now:

| # | Topic | In AutoMind |
|---|---|---|
| 1 | LLM fundamentals | tokens, cost, effort vs. temperature, refusals: `labs/01_tokens_and_effort.py`, [docs/fundamentals.md](docs/fundamentals.md) |
| 2 | Prompt / context engineering | versioned prompts `prompts/*.v1.yaml`, `prompt_registry.py`, source packing and ordering in `context.py` |
| 3 | LangChain / LangGraph | `agents/graph.py` (StateGraph, conditional routing, `Send` fan-out, checkpointer), LangChain tools and retriever |
| 4 | Agent patterns | router + fixed paths for simple questions, planner/researcher/analyst/verifier for complex ones (ADR 003) |
| 5 | Tool calling | 11 tools in `tools/langchain_tools.py`: document search, inventory, review stats, aged price, APR, payment, out-the-door |
| 6 | Memory | thread checkpointer, rolling summary, long-term user facts in pgvector (`agents/memory.py`) |
| 7 | Planning / ReAct | planner node; ReAct researchers (`agents/researcher.py`) |
| 8 | Multi-agent | parallel researchers, analyst, verifier with up to 2 revisions |
| 9 | MCP | `mcp_server.py`: search, inventory, review stats and calculators over stdio or streamable HTTP; HTTP takes the same API keys as bearer tokens and every tool applies the caller's document permissions |
| 10 | RAG / agentic RAG | `retrieval/pipeline.py`; agentic RAG via researchers calling `search_documents` |
| 11 | Vector DB / hybrid search | pgvector HNSW + Postgres full-text, RRF, metadata filters (ADR 001) |
| 12 | Reranking | `bge-reranker-v2-m3` cross-encoder, score floor for abstention (ADR 002) |
| 13 | Evaluation (Ragas / DeepEval) | golden set, experiment ladder, Claude judge, DeepEval agent eval, MLflow, CI gates |
| 14 | Guardrails / injection | `generation/guards.py`, sources-are-data prompting, citation filter, typed SQL filter (ADR 004), red-team set |
| 15 | FastAPI / Docker / K8s | `api/main.py` (SSE, rate limit), `Dockerfile`, `docker-compose.yml`, `deploy/k8s/` |
| 16 | System design | [docs/architecture.md](docs/architecture.md), [docs/decisions](docs/decisions) |
| 17 | Deployment / monitoring / observability | `deploy/eks/`, AgentOps tracer, Prometheus alerts, Grafana dashboard, `/ops/*` (ADR 005) |

## AgentOps and production monitoring

Every request is a run and every node, tool, LLM call, retrieval step and SQL query is a span with latency,
tokens, cost and errors.

- **Prometheus** `/metrics` + **Grafana** dashboard (`deploy/monitoring/`): latency by route, retrieval latency,
  step latency and errors, tokens and spend by model, intents, abstains, verifier rejections, feedback.
- **Alerts:** p95 latency, error rate, failing steps, slow retrieval, cost per request, abstain spikes, API down.
- **Run store:** `/ops/runs`, `/ops/runs/{id}` (span tree), `/ops/summary`, `/ops/slo`, and the AgentOps page in
  the UI.
- **Optional:** Langfuse, the AgentOps SDK, MLflow LangChain autologging.

## Models

| Role | Model | Effort |
|---|---|---|
| Router, query rewrite | `claude-haiku-5-5` | low |
| Answers, analyst, verifier | `claude-sonnet-5-5` | medium |
| Eval judge | `claude-sonnet-5-5` | medium |

The answer call enables the server-side refusal fallback (`fallbacks="default"`). Change models in `.env`.

## Deploy to AWS EKS

See [deploy/eks/README.md](deploy/eks/README.md): eksctl cluster, RDS PostgreSQL with pgvector, ECR, Secrets
Manager, ALB ingress (SSE-friendly idle timeout), HPA, ingest job, ServiceMonitor. CI (`.github/workflows/ci.yml`)
runs lint, tests, golden-set validation and the retrieval ladder with gates on every PR. Billed end-to-end evals
run on PRs labelled `eval` and nightly.
