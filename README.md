# AutoMind AI
<img width="2580" height="1464" alt="image" src="https://github.com/user-attachments/assets/33fc2379-f4b2-4fce-bcdc-55a71ffc00c3" />


An automotive intelligence assistant for a used-car dealership (autocorp.ai). It answers customer and staff
questions from manuals, warranty and pricing policies, inspection reports, vehicle histories, reviews and live
inventory. Every answer is grounded in its sources, carries citations, and says so when a question is out of scope.

Hybrid RAG + SQL on PostgreSQL/pgvector, orchestrated with LangGraph, on Claude. Evaluated against a 320-question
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
make improve STEP=1                # ... then STEP=2 ... STEP=7: watch it pass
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
| 0 naive baseline | 0.865 | 0.770 | 0.783 | 0.000 | 0.712 | FAIL |
| 1 + full-text search, RRF | 0.863 | 0.765 | 0.788 | 0.000 | 0.717 | FAIL |
| 2 + section-aware chunks | 0.905 | 0.888 | 0.899 | 0.000 | 0.854 | FAIL |
| 3 + metadata filters | 0.947 | 0.947 | 0.958 | 0.000 | 0.896 | FAIL |
| 4 + review summaries (data fix) | 0.976 | 0.987 | 1.000 | 0.903 | 0.931 | pass |
| 5 + per-model retrieval | 0.978 | 0.993 | 1.000 | 0.972 | 0.933 | pass |
| 6 + cross-encoder reranker | 0.956 | 0.999 | 1.000 | 0.986 | 0.977 | pass |
| 7 + parent context | **0.992** | **1.000** | **1.000** | **1.000** | **0.994** | pass |

189 retrieval questions; inventory SQL filter F1 1.0 on 66. The full story, including why hybrid search didn't help
here and why step 3 still fails: [docs/evaluation.md](docs/evaluation.md).

**Golden set** (`evals/golden.jsonl`, 320 items): question, expected answer, expected sources, expected contexts
(verbatim passages), expected citations, and for inventory the expected filter and stock numbers. Plus 15
multi-step agent questions and 12 red-team prompts.

**Held-out set** (`evals/heldout.jsonl`, 59 items, `scripts/build_heldout.py`): customer-style questions in the
messy wording of public car forums, not the documents' own wording. Labels come from project data and pass the
same validator as the golden set. Rule: **never tune on it.** `make eval-heldout` reports scores only and never
registers a release. A weakness it finds gets fixed by adding new golden questions, not by editing held-out
labels.

**Negative control** (`evals/golden_broken.jsonl`): the golden set with wrong ground truth in 13 questions.
`make eval-broken` must FAIL the gates; if it passes, the gates aren't checking anything.

### End-to-end results (2026-12-20)

Full golden set, answer and judge model `gpt-4.1-mini`, judge prompt v2:

| Metric | Before fixes | After fixes | Gate |
|---|---|---|---|
| answer correctness | 0.986 | **0.999** | ≥ 0.80 |
| SQL F1 | 0.968 | **1.000** | ≥ 0.90 |
| facts accuracy (review numbers) | 0.556 | **1.000**¹ | report only |
| faithfulness | 0.998 | 0.999 | ≥ 0.90 |
| context precision / recall | 0.994 / 1.000 | 0.994 / 1.000 | ≥ 0.80 / 0.85 |
| citation accuracy | 0.951 | 0.947 | ≥ 0.85 |
| intent / route accuracy | 0.987 | 0.991 | ≥ 0.90 |
| abstention accuracy | 1.000 | 1.000 | ≥ 0.90 |
| p95 latency | 7.5 s | 7.0 s | ≤ 12 s |
| cost per request | $0.00135 | $0.0014 | ≤ $0.03 |
| error rate | 0 | 0 | ≤ 0.02 |

¹ Not an app fix: the 8 "what do customers complain about most" questions expected the average rating
but never asked for it, so every correct answer scored 0.5. They now ask for both (see below).

`make scorecard` reports all 13 gates **PROVEN**: each 95% interval clears its threshold, and all 320 questions
are scored. The fixes came from reading what missed (`make suspects`), and each fix was rechecked on just those
questions (`make eval-check`) before a full rerun:

- **Inventory answers dropped matching cars.** The model re-checked rows the database had already filtered
  ("$25,699 exceeds $26,000"). Prompt `inventory_answer.v3` says the rows are already filtered. The graph also
  checks that every row is cited, retries once, and falls back to a plain list. `v4` mentions a non-clean
  title status.
- **A year on its own became a range.** "2021 SUVs" returned newer cars too. Fixed in `sql_filter.v3`.
- **Warranty-tier questions went to the wrong route.** `router.v3` separates "which cars are sold as-is"
  (inventory, now answered with the tier's policy passage as well) from the rules of a tier (warranty policy).
- **The judge contradicted itself.** v1 scored first and reasoned afterwards, sometimes recording 0 and then
  writing "on reconsideration the answer is correct." `judge.v2` reasons first, then scores. Judge scores
  before and after this change are not strictly comparable.
- **Some labels were wrong, not the app.** q053 and q088 were reworded so each has one right answer, q319 and
  q320 were added for "which cars are sold as-is", and the review questions q103 to q110 now ask for the
  average rating that their expected facts check. Every label change is in `scripts/build_golden.py`, so it
  shows in review and in git.

**Caveats:**
- The same model writes the answers and grades them.
- No golden label has been confirmed by a person yet (`make review ARGS="--status"`: 0 of 320).
- The golden set uses the documents' wording, so these scores are an upper bound. The held-out set is the
  better estimate of real traffic.
- Citation accuracy (0.947) is the weakest gate.

**Repeat run** (17:57, same app version `1d9c44c6`, registered as `automind` version 5, alias `candidate`):
every score within 0.01 of the run above (answer correctness 1.000, citation accuracy 0.949, p95 6.6 s,
$0.00138 per request). The scorecard proves 12 of 13 gates: citation accuracy is INCOMPLETE because in this
run the agent's answer to q102 ("Compare Honda CR-V and Toyota RAV4") listed its sources as plain text instead
of citation tags, so it could not be scored; in the first run the same question cited correctly. A real,
intermittent agent issue that only a second run showed. Still open: q121 and q305 (Cybertruck, Rivian) decline
correctly but via the RAG route, not the out-of-scope route.
- The app and some labels were fixed while looking at golden-set failures, so the golden set has been tuned
  on. Two runs of one app version agree within 0.01, but the intervals cover the number of questions, not
  run-to-run variation.
- The data is synthetic and tidy: about 50 cars, a dozen short documents, summaries computed in advance.
- Held-out results: not run yet (`make eval-heldout`).

### Running the evaluation

The order used for a release, cheapest first:

1. `make test` and `make validate-golden`: free. Every quoted passage exists, every inventory label matches
   the CSV.
2. `make ladder`: free. The retrieval steps on 189 questions, no answer model.
3. `make eval-check`: a few cents. Only the questions you are fixing (`IDS="103|104"` picks others); logs to
   a throwaway MLflow file and lists what missed. Expect a p95 FAIL on a handful of questions: the first one
   pays for loading the models.
4. `make eval`: about 30 minutes and $1. The full golden set. A second run on the same day keeps the first
   report as `*-full.prev.json`.
5. `make eval-compare`: free. What missed, and the scorecard against the earlier run.
6. `make eval-heldout`: about 10 cents. Scores only; compare them with the golden set's, never tune on them.
7. `make eval-broken`: the negative control, which must fail.

When a question misses, `make suspects` says whether the app or the label looks wrong. Fix the app with a
new prompt version (`prompts/*.vN.yaml`, pinned in `agents/graph.py`) so the app version changes, and fix a
label in `scripts/build_golden.py` followed by `make golden`, never by editing `evals/golden.jsonl`.

### Showing what an older prompt got wrong

In the chat UI, the sidebar's **Prompt versions (testing)** panel (staff and admin only) answers with older
prompt versions, side by side with the current ones. Only those test answers change: they skip the answer
cache, keep their own conversation memory, and their traces are labelled `<app version>+test` with the
versions used. Evals never set it, so release scores always measure the pinned versions. Over the API: send
`"prompt_versions": {"router": "v1"}` with a question; `GET /prompts` lists the pinned and available versions.

**Metrics:** context precision, context recall, hit@5, MRR, faithfulness, answer relevancy, answer correctness
(LLM judge), citation accuracy, SQL F1, abstention accuracy, latency p50/p95, retrieval latency, tokens and
cost per request, error rate. Gates in `evals/thresholds.yaml`; everything logged to MLflow.

| Command | Needs an LLM (billed) | What |
|---|---|---|
| `make baseline`, `make improve STEP=n`, `make ladder` | no | retrieval ladder and scorecards |
| `make eval` | yes | end-to-end agent on the full golden set: judge, citations, latency, cost |
| `make eval-quick` | yes | the same on 30 questions, for development |
| `make eval-check IDS="053\|088"` | yes | only the listed questions, then what missed: fast loop while fixing |
| `make eval-compare` | no | after a second `make eval` the same day: what missed, and the scorecard against the first run |
| `make eval-heldout` | yes | held-out questions, scores only, never registers |
| `make eval-broken` | yes | negative control: the gates must FAIL |
| `make suspects` | no | questions that missed a check in the latest report, with whether the label or the app is likely at fault |
| `make scorecard` | no | is the evidence in the latest report strong enough to prove each gate? |
| `make review` | no | a person confirms the golden labels, most debatable first (`.venv/bin/python evals/review.py --golden evals/heldout.jsonl` for the held-out set) |
| `make golden`, `make heldout` | no | rebuild the golden and held-out sets from the data |
| `make validate-golden` | no | every quote is in its document and every citation names a real section, for both sets |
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
