Retrieval ladder on 189 golden questions with reference passages.

| Rung | Change | context_precision | context_recall | hit_rate_at_5 | min_category_recall | mrr | retrieval_p95_ms |
|---|---|---|---|---|---|---|---|
| v0_baseline | Fixed 600-char chunks, dense vector search only, top 4, no filters, no review summaries | 0.865 | 0.77 | 0.783 | 0 | 0.712 | 15.6 |
| v1_hybrid_bm25 | Add Postgres full-text (BM25-like) search fused with RRF | 0.863 | 0.765 | 0.788 | 0 | 0.717 | 17.8 |
| v2_section_chunks | Section-aware chunks that carry the document title and section path | 0.905 | 0.888 | 0.899 | 0 | 0.854 | 17.5 |
| v3_metadata_filters | Filter by document type (from intent), model and stock number | 0.947 | 0.947 | 0.958 | 0 | 0.896 | 16.7 |
| v4_review_summaries | Per-model review summaries built from the reviews table (a data fix) | 0.976 | 0.987 | 1.0 | 0.903 | 0.931 | 17.3 |
| v5_per_model_retrieval | Comparisons search once per model and interleave results | 0.978 | 0.993 | 1.0 | 0.972 | 0.933 | 27.8 |
| v6_reranker | Cross-encoder reranker (bge-reranker-v2-m3) over the fused top 30, keep 8 | 0.956 | 0.999 | 1.0 | 0.986 | 0.977 | 518.6 |
| v7_parent_context | Parent-child retrieval - search small chunks, give the LLM each chunk's parent | 0.992 | 1.0 | 1.0 | 1.0 | 0.994 | 514.5 |
| v8_query_rewrite | Claude Haiku rewrites the question into a standalone search query | skipped | skipped | skipped | skipped | skipped | skipped |

SQL layer: F1 1.0 on 66 inventory questions with labelled filters.
