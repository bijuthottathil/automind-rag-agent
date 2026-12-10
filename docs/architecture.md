# Architecture

## Ingestion (runs when a document changes)
1. `scripts/download_corpus.py` fetches PDFs listed in `data/sources.yaml`.
2. `ingest/parse.py` uses Docling to emit headings, text and tables with page numbers.
3. `ingest/chunk.py` splits on headings (max ~1,800 chars), keeps tables whole, and records the section path and page range.
4. `ingest/pipeline.py` skips files whose SHA-256 is unchanged, and within a changed file embeds only chunks whose hash is new.

## Query path (per request)
1. Optional query rewrite with Claude Haiku 5.5 (expands abbreviations such as GDP, MKT, CRT).
2. Keyword search (`websearch_to_tsquery`, `ts_rank_cd`, section path weighted higher) and vector search (HNSW, cosine), top 30 each.
3. Reciprocal rank fusion (k = 60).
4. Cross-encoder rerank to the top 8; scores pass through a sigmoid to 0..1.
5. Evidence gate: abstain unless the top score and the count of strong chunks clear the thresholds in `config.py`.
6. Claude Sonnet 5.5 answers from numbered `<source>` blocks and cites `[n]`; citations map back to doc, section and pages.

## Quality loop
- PR: lint, unit tests, eval gate on 30 golden questions (`evals/thresholds.yaml`).
- Nightly: full golden set plus Ragas faithfulness, context recall and answer relevancy.
- Thumbs-down feedback is stored in `feedback`; reviewed items move into `evals/golden.jsonl`.

## Agent path (`POST /agent`)
1. `load_context`: recall long-term user facts (pgvector), fold old turns into a summary.
2. `router` (Claude Haiku 5.5, structured output): `rag` | `agentic` | `out_of_scope`. Inputs that look like injection are refused before any LLM call.
3. `rag`: the fast path above. Cheapest and lowest latency; most questions should land here.
4. `planner`: 2 to 4 independent tasks, then `Send` fans out one ReAct `researcher` per task in parallel.
5. `researcher`: a LangGraph ReAct loop over tools (search, get_section, list_sources, analyze_temperature_log, mean_kinetic_temperature), capped at 12 steps. It re-queries when evidence is weak.
6. `analyst`: drafts from findings only, keeping `[source, p. N]` tags.
7. `verifier`: deterministic tag check against the evidence, then an LLM judge. Up to 2 revisions; otherwise the answer ships with a warning.
8. `save_memory`: extracts durable user facts.

Short-term memory is the LangGraph checkpointer keyed by `thread_id` (InMemorySaver locally, Postgres saver in production).

## Monitoring
- Langfuse: one trace per request; LangGraph nodes, LLM calls and tool calls as spans with cost.
- Prometheus: requests by route, latency histogram, abstains, tool calls, verifier rejections, feedback. Alerts in `deploy/monitoring/alerts.yml`.
