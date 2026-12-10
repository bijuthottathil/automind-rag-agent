Retrieval ladder on 92 golden questions with reference passages.

| Rung | Change | context_precision | context_recall | hit_rate_at_5 | min_category_recall | mrr | retrieval_p95_ms |
|---|---|---|---|---|---|---|---|
| v0_baseline | Fixed 600-char chunks, dense vector search only, top 4, no filters, no review summaries | 0.78 | 0.701 | 0.717 | 0 | 0.667 | 17.5 |
| v1_hybrid_bm25 | Add Postgres full-text (BM25-like) search fused with RRF | 0.773 | 0.701 | 0.728 | 0 | 0.672 | 18.2 |
| v2_section_chunks | Section-aware chunks that carry the document title and section path | 0.849 | 0.796 | 0.804 | 0 | 0.743 | 25.4 |
| v3_metadata_filters | Filter by document type (from intent), model and stock number | 0.896 | 0.897 | 0.913 | 0 | 0.805 | 18.0 |
| v4_review_summaries | Per-model review summaries built from the reviews table (a data fix) | 0.968 | 0.978 | 1.0 | 0.875 | 0.887 | 18.1 |
| v5_per_model_retrieval | Comparisons search once per model and interleave results | 0.964 | 0.986 | 1.0 | 0.95 | 0.88 | 31.7 |
| v6_reranker | Cross-encoder reranker (bge-reranker-v2-m3) over the fused top 30, keep 8 | 0.928 | 0.997 | 1.0 | 0.975 | 0.976 | 530.0 |
| v7_query_rewrite | Claude Haiku rewrites the question into a standalone search query | skipped | skipped | skipped | skipped | skipped | skipped |

SQL layer: F1 1.0 on 18 inventory questions with labelled filters.
