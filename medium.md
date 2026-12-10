# Building RegRAG: A Production-Grade RAG and Multi-Agent Copilot for Pharma Cold-Chain Compliance

*How I designed a retrieval-augmented generation system that cites the page it answers from, refuses when it doesn't know, and fails its own CI build when quality drops.*

---

Most RAG demos stop at "upload a PDF, ask a question." They look great in a screen recording, then fall apart on the first table, the first cross-reference, or the first question the documents don't actually answer.

I wanted to build something closer to what a regulated company would actually trust. **RegRAG** is a compliance copilot that answers cold-chain and Good Distribution Practice (GDP) questions over public pharmaceutical regulations. Every factual sentence cites its source page. When the evidence is weak, it says "Not covered by the sources." And when a code change makes retrieval or citations worse, the CI pipeline fails.

On top of the classic RAG path, RegRAG has an **agent mode**: a LangGraph multi-agent graph with tool calling, short- and long-term memory, an MCP server, and DeepEval-based agent evaluation. The project is a single use case that covers 17 core topics of modern LLM engineering, from transformer fundamentals to production observability.

Code: [github.com/bijuthottathil/regrag-coldchain-copiliot](https://github.com/bijuthottathil/regrag-coldchain-copiliot)

---

## The problem

A QA or logistics lead at a pharma distributor asks questions like:

- *"How often should temperature and humidity alarms be checked?"*
- *"How do WHO's logger recording intervals differ between warehouse mapping and shipping container qualification?"*
- *"Our logger read 12 °C for 70 minutes during a tarmac delay on a 2–8 °C shipment. What was the mean kinetic temperature, and what decides whether that excursion is acceptable?"*

The answers live in long, versioned regulatory PDFs full of numbered clauses, tables, and cross-references between documents. Getting a number wrong (2.0 °C vs 0.5 °C tolerance) is not a cosmetic bug; it is a compliance finding.

So the bar is:

1. **Grounded**: every claim traceable to a page.
2. **Honest**: abstain instead of guessing.
3. **Measured**: quality is a number in CI, not a vibe.
4. **Operable**: traced, monitored, deployable.

---

## The corpus

All sources are public:

| Source | What it covers |
| --- | --- |
| WHO TRS 961 Annex 9 | Model guidance for storage and transport of time- and temperature-sensitive pharmaceutical products |
| WHO TRS 961 Annex 9, Supplements 7, 8, 11–15 | Storage qualification, temperature mapping, refrigerated vehicles, road/air transport, shipping containers, route profiling, transport monitoring |
| WHO TRS 1025 Annex 7 (2020) | Good storage and distribution practices for medical products |
| ICH Q1 (Step 4, 2026) | Stability testing of drug substances and products |
| EU GDP 2013/C 343/01, 21 CFR 211 and 203 | EU and US distribution and cGMP rules (manual download; the sites block automated clients) |

That is 10 PDFs and 405 pages downloaded automatically, plus three manual sources. These documents are hard for retrieval: long, versioned, full of tables and numbered clauses that point at each other.

---

## What makes it "production" and not a demo

Compared with a typical first RAG project (and with my own earlier cold-chain SOP project, which used dense vectors in Pinecone plus a hash cache):

| Capability | Typical demo | RegRAG |
| --- | --- | --- |
| Retrieval | Dense vectors only | Hybrid BM25 + dense, fused with RRF, then cross-encoder reranking |
| Chunking | Fixed-size | Clause- and table-aware, with section path and page metadata |
| Answers | Free text | Inline citations to the page; abstain path when evidence is weak |
| Quality | Manual spot checks | 91-item golden set, Ragas + DeepEval metrics gated in CI |
| Ops | Local script | Hash-cached ingestion, Langfuse tracing, Prometheus metrics, Docker + k8s |

**Definition of done:** faithfulness ≥ 0.90, context recall ≥ 0.85, correct abstention on ≥ 90% of out-of-scope questions, p95 latency under 6 s, and cost under $0.01 per query, all published in the README.

---

## Architecture

![RegRAG architecture: ingestion and query paths](docs/images/architecture.png)

Two paths share one Postgres instance.

**Ingestion** runs only when a document changes:

1. **Docling** parses each PDF and keeps headings, tables, and page numbers.
2. A **clause-aware chunker** splits on headings (about 1,800 characters max), keeps tables whole, and records the section path ("Chapter 9 > 9.2 Temperature control") and page range.
3. A **SHA-256 hash** per document and per chunk means only changed chunks are re-embedded.
4. Chunks land in **Postgres 16** with a pgvector HNSW index and a weighted full-text `tsvector` (section path weighted above body text).

**The query path** runs per request:

1. **Query rewrite** with Claude Haiku 5.5 expands abbreviations (GDP, MKT, CRT) into the formal regulatory terms the documents use.
2. **Keyword search** (`websearch_to_tsquery` + `ts_rank_cd`) and **vector search** (cosine on HNSW), top 30 each.
3. **Reciprocal rank fusion** (k = 60) merges the two lists without calibrating their scores.
4. A **cross-encoder reranker** (bge-reranker-v2-m3) picks the top 8, with scores squashed to 0..1.
5. An **evidence gate** checks the top reranker score and how many chunks clear a threshold. Below that, the API returns "Not covered by the sources" and never calls the generator.
6. **Claude Sonnet 5.5** answers from numbered `<source>` blocks and cites `[n]`; each `[n]` maps back to document, section, and page.

### Agent mode

![Agent mode: LangGraph supervisor graph](docs/images/agent-graph.png)

`POST /agent` runs a LangGraph graph:

- **Load context** recalls durable facts about the user from long-term memory and folds older turns into a rolling summary.
- A **router** (Claude Haiku 5.5, structured output) chooses one of three paths: `rag` for single-lookup questions, `agentic` for multi-step ones, `out_of_scope` for off-topic or injected inputs.
- The **planner** breaks a hard question into 2–4 independent tasks, and LangGraph's `Send` fans them out to **parallel ReAct researchers**.
- Each **researcher** is a ReAct loop (reason → call a tool → observe → repeat, capped at 12 steps) over typed tools: `search_regulations`, `get_section`, `list_sources`, `analyze_temperature_log`, `mean_kinetic_temperature`, `list_logger_files`, `analyze_logger_file`. Researchers re-query when evidence is weak. That is **agentic RAG**.
- An **analyst** drafts from findings only, keeping `[source, p. N]` tags.
- A **verifier** first checks deterministically that every citation tag exists in the gathered evidence, then asks an LLM judge. Failures loop back to the analyst, at most twice; after that the answer ships with an explicit warning.
- **Save memory** extracts durable user facts (markets, temperature classes, role) for next time.

Most questions stay on the cheap fast path. Only genuinely multi-step questions pay for the agent team.

---

## Covering 17 LLM engineering topics in one use case

Each topic maps to a feature a reviewer can open in the repo and see working in the demo.

| # | Topic | Feature in RegRAG | Where in the repo | Week |
| --- | --- | --- | --- | --- |
| 1 | LLM fundamentals and transformer architecture | Token budgeting, attention-aware evidence ordering, sampling lab with measured results | `context.py`, `labs/01_tokens_and_sampling.py`, `docs/fundamentals.md` | 1 |
| 2 | Prompt and context engineering | Versioned prompt registry; context packing with dedup, budget and edge ordering; memory layering | `prompts/*.yaml`, `prompt_registry.py`, `context.py` | 4 |
| 3 | LangChain and LangGraph | Supervisor StateGraph, ReAct subgraph, LangChain tools and a custom retriever | `agents/graph.py`, `agents/researcher.py`, `tools/langchain_tools.py` | 6 |
| 4 | Agent architecture and design patterns | Router, plan-and-execute, ReAct, reflection (verifier), supervisor fan-out | `agents/graph.py` | 6 |
| 5 | Tool calling and function calling | Typed tools: search, get section, list sources, temperature-log analysis, MKT, logger files | `tools/` | 6 |
| 6 | Agent memory, short and long term | Thread checkpointer plus rolling summary; durable user facts recalled from pgvector | `agents/memory.py`, `user_memory` table | 7 |
| 7 | Planning, reasoning and ReAct | Planner node; ReAct researcher loop capped at 12 steps | `agents/graph.py`, `agents/researcher.py` | 6 |
| 8 | Multi-agent systems and collaboration | Planner, parallel researchers via `Send`, analyst, verifier | `agents/graph.py` | 6 |
| 9 | MCP architecture and protocol | MCP server exposing tools and resources over stdio and streamable HTTP | `mcp_server.py` | 7 |
| 10 | RAG and agentic RAG | Fast hybrid RAG path plus agent-driven retrieval that re-queries on weak evidence | `retrieval/`, `agents/researcher.py` | 2–6 |
| 11 | Vector databases and hybrid search | pgvector HNSW + Postgres full-text fused with RRF; Pinecone ablation | `retrieval/hybrid.py`, `db/schema.sql` | 3 |
| 12 | Reranking and retrieval optimization | Cross-encoder reranker, query rewrite, ablation ladder | `retrieval/rerank.py`, `retrieval/rewrite.py` | 3 |
| 13 | Evaluation with Ragas and DeepEval | Ragas RAG metrics; DeepEval tool correctness, faithfulness, G-Eval precision, route accuracy | `evals/run_eval.py`, `evals/agent_eval.py` | 5, 7 |
| 14 | Guardrails, hallucinations and prompt injection | Input and retrieved-text injection filters, abstain gate, citation verifier, red-team set in CI | `generation/guards.py`, `evals/redteam_eval.py` | 4, 7 |
| 15 | FastAPI, Docker and Kubernetes | SSE endpoints `/ask` and `/agent`, Compose stack, k8s with probes and HPA | `api/main.py`, `docker-compose.yml`, `deploy/k8s/` | 5, 8 |
| 16 | Agentic AI system design | Fast path vs agent path tradeoffs on cost and latency, ADRs, failure modes | `docs/architecture.md`, `docs/decisions/` | 8 |
| 17 | Production deployment, monitoring and observability | Langfuse traces per node and tool; Prometheus metrics and alerts; Grafana; GHCR deploy | `observability.py`, `metrics.py`, `deploy/monitoring/` | 8 |

A few of these deserve a closer look.

### Context engineering, not just prompt engineering

`context.py` decides what goes into the window, in what order, within budget:

- **Token budget:** evidence is capped at 6,000 tokens, so latency and cost are predictable.
- **Dedup:** near-duplicate chunks from the same section are dropped.
- **Edge ordering:** models attend best to the start and end of long contexts ("lost in the middle"), so the strongest chunk goes first and the second strongest goes last.
- **Layering:** system rules → long-term user facts → conversation summary → evidence → question.

Prompts live in `prompts/*.yaml` with versions (`answer.v1`, `router.v1`, …), so every prompt change is reviewed, diffed, and tagged on the Langfuse trace.

### Deterministic tools instead of LLM arithmetic

Cold chain is full of calculations an LLM should never do in its head. **Mean kinetic temperature** uses the Haynes equation with ΔH = 83.144 kJ/mol:

```math
T_{k} = \frac{\Delta H / R}{-\ln\left(\frac{1}{n}\sum_{i=1}^{n} e^{-\Delta H / (R\,T_i)}\right)}
```

The agent calls `analyze_logger_file`, which returns minutes below and above range, the longest excursion, min, max, and MKT as JSON. The model's job is to interpret the numbers against the regulations, not to compute them.

### MCP: the same tools, everywhere

`mcp_server.py` exposes the tools and two resources (`regrag://sources`, `regrag://loggers`) using the MCP Python SDK v2. Note that v2 renamed `FastMCP` to `MCPServer`. Claude Desktop, Claude Code, or any other MCP client can then search the regulations and analyze a logger file directly, without going through the RegRAG API.

### Memory

- **Short-term:** a LangGraph checkpointer keyed by `thread_id` holds the conversation; a rolling summary folds older turns in once the thread gets long.
- **Long-term:** after each turn, Claude Haiku extracts durable facts ("ships 2–8 °C biologics to the EU by air") into a `user_memory` table with embeddings, recalled by similarity at the start of the next turn.

---

## Tech stack and tradeoffs

The stack keeps one database for both search modes and makes every model swappable behind an interface, so the README can show measured A/B results instead of opinions.

| Layer | Choice | Why | Alternative to A/B test |
| --- | --- | --- | --- |
| Parsing | Docling | Keeps layout, tables and headings from regulatory PDFs | Unstructured, PyMuPDF |
| Store | Postgres 16 + pgvector + full-text search | Hybrid search in one service, SQL metadata filters, cheap to host | Pinecone sparse-dense |
| Embeddings | bge-small-en-v1.5 (local) | Free, fast, good-enough baseline | Voyage, bge-m3 |
| Fusion | Reciprocal rank fusion | No score calibration needed | Weighted score blend |
| Reranker | bge-reranker-v2-m3 (local) | Strong open cross-encoder | Cohere Rerank |
| Generation | Claude Sonnet 5.5 | Strong grounding and citation following | Claude Haiku 5.5 for cost |
| Query rewrite, router | Claude Haiku 5.5 | Cheap and fast | No rewrite (ablation) |
| API | FastAPI with SSE streaming | Async, typed, easy to test | |
| UI | Chainlit | Renders agent steps, citations and feedback | Next.js |
| Orchestration | LangGraph 1.x StateGraph with `Send` fan-out | Explicit, testable control flow; checkpointing built in | |
| Tool protocol | MCP Python SDK v2 (`MCPServer`) | Tools usable from Claude Desktop, Claude Code or other agents | |
| RAG evals | Ragas + pytest, Claude as judge | Standard metrics plus CI-friendly asserts | DeepEval |
| Agent evals | DeepEval (tool correctness, faithfulness, G-Eval) | Scores tool use and agent answers, not just retrieval | |
| Tracing | Langfuse | Per-step spans, cost, prompt versions | MLflow tracing |
| Metrics | Prometheus + Grafana | Latency, route mix, abstain and verifier-reject rates with alerts | |
| Packaging | Docker Compose, k8s manifests | Local parity and a k8s story | Helm chart |

Each "alternative" becomes one ablation in the eval report, such as reranker on vs off, or Pinecone vs pgvector.

---

## Evaluation strategy

Every pull request runs a fast eval on 30 golden questions plus the red-team set, and fails if any gated metric drops below its threshold. A nightly job runs the full set, Ragas, and the agent eval, then commits the scores.

### The golden set

`evals/golden.jsonl` has **91 items**:

- **66 single-hop** factual questions
- **10 multi-hop** questions that need two or three documents (for example, logger recording intervals for warehouse mapping vs shipping container qualification)
- **15 out-of-scope or trick** questions where the correct behavior is to abstain, including fabrication bait like "Quote the EU GDP clause on drone delivery"

Every reference carries a source, a page, and a **verbatim evidence quote**. `make validate-golden` re-reads the PDFs and confirms that all 89 quotes appear on the cited pages. A golden set you can't verify is just another source of hallucinations.

The items were drafted with Claude from the source text and are marked `reviewed_by: null` until a human reviews them.

### Metrics and gates

| Metric | What it checks | Tool | CI gate |
| --- | --- | --- | --- |
| Retrieval hit rate @5 | Expected page is in the top 5 chunks | Custom, no LLM | ≥ 0.85 |
| MRR @10 | How high the right chunk ranks | Custom, no LLM | Report only |
| Context recall | Retrieved text covers the reference answer | Ragas | ≥ 0.85 |
| Faithfulness | Every claim is supported by retrieved context | Ragas | ≥ 0.90 |
| Answer relevance | Answer addresses the question | Ragas | ≥ 0.85 |
| Citation accuracy | Each cited page contains the supporting text | Custom | ≥ 0.95 |
| Abstention accuracy | Out-of-scope questions get "Not covered" | Custom | ≥ 0.90 |
| p95 latency, cost per query | Speed and spend | Langfuse export | Report only |

### Agent evals with DeepEval

`evals/agent_golden.jsonl` has 15 agent questions, several built on **synthetic logger files** (a tarmac heat excursion, a freeze risk, a summer room-temperature parcel, a cold-room door opening, and a clean run). Each item lists the expected route, the expected tools, and the numbers the tools should compute.

| Metric | Gate |
| --- | --- |
| Route accuracy | ≥ 0.90 |
| Tool correctness (DeepEval) | ≥ 0.70 |
| Faithfulness to gathered evidence (DeepEval) | ≥ 0.85 |
| "Regulatory precision" G-Eval rubric | ≥ 0.70 |
| Tool-computed facts present in the answer | ≥ 0.90 |

A **red-team set** (direct injection, role-play jailbreak, false premise, fabrication bait) runs on every PR; any leak fails the build.

### The ablation ladder

Baseline dense-only → + BM25 hybrid → + reranker → + query rewrite → + clause-aware chunking. Plotting each metric up the ladder shows reviewers what every layer actually bought.

### Feedback loop

Thumbs-down answers land in a `feedback` table. Once a human reviews them, they graduate into the golden set, so the eval grows with real failures.

---

## Deploy and operations

The demo runs on managed Postgres plus a container for the API and UI; the same images run on minikube from the k8s manifests.

| Environment | Where | Purpose |
| --- | --- | --- |
| Local | Docker Compose: Postgres + pgvector, API, Chainlit, MCP server, Prometheus, Grafana | Development and evals |
| k8s | minikube using `deploy/k8s/` | Deployments, HPA, readiness and liveness probes, Secrets |
| Public demo | Cloud Run or Fly.io for the app, Neon or Supabase Postgres | Live portfolio URL |

**CI/CD with GitHub Actions**

1. On every PR: ruff, unit tests, corpus download and golden-quote validation, then the fast eval and red-team gates.
2. On merge to main: build and push the image to GHCR, then deploy to the demo host.
3. Nightly: full Ragas eval, DeepEval agent eval, red team; reports committed to `evals/reports/`.

**Operations**

- **Tracing:** one Langfuse trace per query, with spans for rewrite, BM25, vector, fusion, rerank, and generation. In agent mode, a LangChain callback turns every LangGraph node, LLM call, and tool call into a span.
- **Metrics:** Prometheus scrapes `/metrics` for requests by route, latency, abstains, tool calls, verifier rejections, and feedback. Alerts fire on p95 latency above 10 s, an abstain-rate spike (usually an ingestion or retrieval regression), or a high verifier-reject rate.
- **Incremental ingestion:** content hashes per document and per chunk, so only changed clauses are re-embedded.
- **Guardrails:** prompt-injection filters on user input and retrieved text, a per-IP rate limit, and a monthly spend cap on the API key.
- **Health:** `/healthz` and `/readyz` for k8s probes; structured JSON logs.
- **Demo safety:** no user uploads on the public demo; API keys only in the host's secret store.

---

## Build plan

![RegRAG build plan by week](docs/images/timeline.png)

Eight one-week milestones, assuming about 10 hours a week (holiday weeks may stretch it to 10).

| Week | Exit criteria |
| --- | --- |
| 1 | 5+ regulations parsed; chunks carry doc, section path and page; re-ingest skips unchanged docs; tokens and sampling lab numbers recorded |
| 2 | Dense-only retrieval works; 40 reviewed golden questions; hit rate @5 measured |
| 3 | Hybrid + RRF + reranker beat the baseline on hit rate @5; ablation table drafted |
| 4 | Answers stream with page citations; prompts versioned; context packing on; out-of-scope questions abstain; injection test passes |
| 5 | PR eval gate blocks a regression; Langfuse shows cost and latency per step; `/ask` and Chainlit UI live locally |
| 6 | `/agent` routes questions; planner fans out to parallel ReAct researchers; verifier rejects an uncited draft in a test |
| 7 | Long-term memory recalls a user fact in a new thread; MCP server works from Claude Desktop; DeepEval and red-team gates pass |
| 8 | Public URL live; Prometheus alerts and Grafana board up; README with diagrams, scores, "what didn't work"; write-up published |

---

## Repo layout

```
regrag/
├── src/regrag/
│   ├── config.py, db.py           settings, Postgres pool
│   ├── context.py                 token budget, dedup, edge ordering
│   ├── prompt_registry.py         loads versioned prompts
│   ├── ingest/                    Docling parse, clause chunking, hash-cached pipeline
│   ├── retrieval/                 BM25, vector, RRF, reranker, rewrite, LangChain retriever
│   ├── generation/                cited answers, abstain gate, guards
│   ├── agents/                    LangGraph graph, ReAct researcher, memory, state
│   ├── tools/                     cold-chain calcs, logger files, retrieval tools, LangChain wrappers
│   ├── mcp_server.py              MCP server over stdio or HTTP
│   ├── api/main.py                /ask, /agent (SSE), /feedback, /metrics, health
│   └── observability.py, metrics.py   Langfuse, Prometheus
├── prompts/                       router, planner, researcher, analyst, verifier, memory, answer
├── ui/app.py                      Chainlit, shows agent steps live
├── data/                          sources.yaml, synthetic logger files
├── evals/                         golden sets, Ragas run, DeepEval agent eval, red team, thresholds
├── labs/                          LLM fundamentals experiments
├── tests/                         unit tests (graph, MCP, tools, context, citations)
├── deploy/                        k8s manifests, Prometheus config and alerts
├── .github/workflows/             CI with eval + red-team gates, nightly full evals
├── docs/                          architecture, fundamentals, ADRs, images
└── docker-compose.yml, Dockerfile, Makefile, pyproject.toml, README.md
```

---

## Lessons so far

- **Verify your library versions as you go.** The MCP Python SDK v2 renamed `FastMCP` to `MCPServer`, and DeepEval renamed its test-case params. Code written from memory would have broken on install.
- **Make the golden set checkable.** Requiring a verbatim quote per reference turned "I think this is on page 23" into a test that either passes or fails.
- **Keep the fast path fast.** Routing simple questions away from the agent team is the biggest lever on cost and latency.
- **Never let the model do arithmetic that matters.** MKT and excursion minutes come from a tested function; the model interprets them.
- **Some public regulators block automated downloads.** EU GDP and the eCFR had to be manual. Plan for that in CI.

A "What didn't work" section, with numbers, will follow once the ablations run. That honest section is often the part reviewers remember.

---

## Showcase checklist

- [ ] Live demo URL and a 90-second screen recording at the top of the README
- [ ] Architecture and agent diagrams with a one-paragraph "how a query flows"
- [ ] Eval scores table with the ablation ladder and a CI badge
- [ ] ADRs for pgvector vs Pinecone, RRF, the reranker, and router + agent design
- [ ] "What didn't work" with numbers
- [ ] Cost and latency per query from Langfuse
- [ ] This write-up, linked from LinkedIn and the repo

*RegRAG is a portfolio project, not legal or regulatory advice. All sources are public; check each publisher's reuse terms before hosting a public demo.*
