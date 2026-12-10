# 0001: Use Postgres (pgvector + full-text) for hybrid search

**Status:** proposed

## Context
The earlier cold-chain project used Pinecone for dense retrieval. RegRAG needs keyword and vector search, metadata filters by source, and a feedback table.

## Decision
Use one Postgres 16 instance with pgvector (HNSW) and built-in full-text search, fused with reciprocal rank fusion in application code.

## Consequences
- One service to run locally, in CI and in the demo; SQL filters and joins come for free.
- Postgres `ts_rank_cd` is not true BM25. Measure it against Pinecone sparse-dense in the ablation and record the result here.
