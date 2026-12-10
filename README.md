# RegRAG: cold-chain compliance copilot

Ask questions about pharmaceutical cold-chain and Good Distribution Practice regulations and get answers cited to the page, or an honest "Not covered by the sources."

> **Live demo:** _TODO_ · **Demo video:** _TODO_ · ![ci](https://github.com/bijuthottathil/regrag-coldchain-copiliot/actions/workflows/ci.yml/badge.svg)

## Why this is more than a demo

- **Hybrid retrieval**: Postgres full-text and pgvector, fused with reciprocal rank fusion, then a cross-encoder reranker.
- **Clause-aware ingestion**: Docling keeps headings and tables; every chunk carries its section path and pages. Only changed chunks are re-embedded.
- **Trustworthy answers**: page-level citations, an evidence gate that abstains, and a filter for prompt injection in retrieved text.
- **Evals in CI**: a reviewed golden set; PRs fail when retrieval, citation or abstention scores drop. Ragas runs nightly.
- **Ops**: Langfuse traces with cost and latency per step, SSE streaming, k8s manifests with probes and HPA.

## Agent mode

`POST /agent` runs a LangGraph multi-agent graph. A router sends simple questions down the fast RAG path, refuses out-of-scope or injected ones, and sends multi-step questions (comparisons across regulations, temperature-log analysis) to a planner. The planner fans out to parallel ReAct researchers that call tools, an analyst drafts the answer, and a verifier checks every citation against the gathered evidence before anything is returned. Conversations keep short-term memory per thread and long-term facts per user. The same tools are served over MCP, so Claude Desktop or Claude Code can use them directly.

## Topic coverage

| # | Topic | Where it lives |
| --- | --- | --- |
| 1 | LLM fundamentals and transformers | `context.py` token budget and edge ordering, `labs/01_tokens_and_sampling.py`, `docs/fundamentals.md` |
| 2 | Prompt and context engineering | `prompts/*.yaml` versioned registry, `context.py` packing, memory layering |
| 3 | LangChain and LangGraph | `agents/graph.py`, `agents/researcher.py`, `tools/langchain_tools.py`, `retrieval/langchain_retriever.py` |
| 4 | Agent architecture and design patterns | Router, plan-and-execute, ReAct, reflection (verifier), supervisor fan-out |
| 5 | Tool calling | `tools/`: search, get_section, list_sources, temperature-log analysis, MKT |
| 6 | Agent memory | `agents/memory.py`: thread checkpointer + rolling summary; `user_memory` table with pgvector |
| 7 | Planning, reasoning, ReAct | `planner` node, ReAct researcher loop with a step limit |
| 8 | Multi-agent systems | Planner, parallel researchers (`Send`), analyst, verifier |
| 9 | MCP | `mcp_server.py` (MCP Python SDK v2), stdio and streamable HTTP |
| 10 | RAG and agentic RAG | `/ask` fast path; agent-driven retrieval with re-querying |
| 11 | Vector databases and hybrid search | pgvector HNSW + Postgres full-text + RRF; Pinecone ablation |
| 12 | Reranking and retrieval optimization | Cross-encoder reranker, query rewrite, ablation ladder |
| 13 | Evaluation: Ragas, DeepEval | `evals/run_eval.py` (Ragas), `evals/agent_eval.py` (DeepEval) |
| 14 | Guardrails, hallucinations, prompt injection | `generation/guards.py`, abstain gate, citation verifier, `evals/redteam_eval.py` in CI |
| 15 | FastAPI, Docker, Kubernetes | `api/main.py` SSE, `docker-compose.yml`, `deploy/k8s/` |
| 16 | Agentic AI system design | `docs/architecture.md`, `docs/decisions/` |
| 17 | Deployment, monitoring, observability | Langfuse traces, Prometheus `/metrics` + alerts, Grafana, GHCR deploy |

## Architecture

_TODO: export the diagram from the project plan to `docs/architecture.png`._

```
PDFs -> Docling -> clause chunker -> hash + embed -> Postgres (pgvector + full-text)
question -> rewrite (Claude Haiku) -> BM25 + vector -> RRF -> rerank -> evidence gate
         -> Claude answer with [n] citations  |  "Not covered by the sources."
```

## Results

| Config | Hit@5 | MRR@10 | Faithfulness | Context recall | Citation acc. | Abstention acc. | p95 latency |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dense only | | | | | | | |
| + BM25 hybrid (RRF) | | | | | | | |
| + reranker | | | | | | | |
| + query rewrite | | | | | | | |
| + clause-aware chunking | | | | | | | |

## What didn't work

_TODO: an honest note with numbers, such as a chunk size or fusion weight that hurt recall._

## Quick start

```bash
cp .env.example .env            # add ANTHROPIC_API_KEY
make install
make up                         # Postgres + pgvector with the schema
make corpus                     # fill URLs in data/sources.yaml first
make ingest
make api                        # http://localhost:8000/docs
make ui                         # http://localhost:8001
make test && make eval
make agent-eval && make redteam
make mcp                        # MCP server over stdio
docker compose up               # full stack incl. MCP, Prometheus, Grafana
```

## Repo layout

| Path | What lives there |
| --- | --- |
| `src/regrag/agents/` | LangGraph supervisor graph, ReAct researcher, memory |
| `src/regrag/tools/` | Cold-chain calculations and retrieval tools |
| `src/regrag/mcp_server.py` | MCP server exposing the tools |
| `prompts/` | Versioned prompts |
| `labs/` | Fundamentals experiments |
| `deploy/monitoring/` | Prometheus config and alert rules |
| `src/regrag/ingest/` | Docling parsing, clause-aware chunking, incremental pipeline |
| `src/regrag/retrieval/` | Embeddings, keyword + vector search, RRF, reranker, query rewrite |
| `src/regrag/generation/` | Prompts, guards, cited answers, abstain gate |
| `src/regrag/api/` | FastAPI with SSE streaming, feedback, health checks |
| `ui/` | Chainlit front end |
| `evals/` | Golden set, metrics, thresholds, reports |
| `deploy/k8s/` | Deployment, Service, HPA, Secret template |
| `docs/decisions/` | Architecture decision records |

## Data

| Data | Size | Where |
| --- | --- | --- |
| Regulation corpus | 10 public PDFs, 405 pages (WHO TRS 961 Annex 9 + 7 technical supplements, WHO TRS 1025 Annex 7, ICH Q1 2026); EU GDP and 21 CFR 211/203 are manual downloads | `data/sources.yaml`, `make corpus` |
| RAG golden set | 91 items: 66 single-hop, 10 multi-hop, 15 out-of-scope; every reference has a page and a verbatim evidence quote | `evals/golden.jsonl`, `make validate-golden` |
| Agent golden set | 15 items with expected route, tools and tool-computed facts | `evals/agent_golden.jsonl` |
| Red-team set | 4 injection, jailbreak, false-premise and fabrication prompts | `evals/redteam.jsonl` |
| Logger files | 5 **synthetic** temperature logs with expected excursion summaries | `data/logs/`, `make logs` |

Golden items were drafted by Claude from the source text and are marked `reviewed_by: null` until a human reviews them.

## Corpus and licensing

All sources are public regulations and guidance (see `data/sources.yaml`). Check each publisher's reuse terms before hosting the demo. This project is not legal or regulatory advice.
