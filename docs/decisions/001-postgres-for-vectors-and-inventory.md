# ADR 001: One Postgres for vectors, full-text and inventory

**Status:** accepted

**Context.** The spec allows pgvector or Chroma for documents and needs PostgreSQL for inventory anyway.

**Decision.** Use Postgres 16 with pgvector (HNSW, cosine) and a generated `tsvector` column on `chunks`, next
to the `vehicles` and `reviews` tables.

**Why.** One database to run, back up and secure (RDS on AWS). Metadata filters are plain `WHERE` clauses joined
to `documents`. Full-text search comes free, so hybrid search needs no second engine. Traces and feedback live in
the same place, so ops queries can join answers to their runs.

**Trade-offs.** `ts_rank_cd` is not true BM25. At tens of millions of chunks a dedicated engine (OpenSearch,
Vespa) may be worth it; the `retrieval/hybrid.py` interface keeps that swap local.
