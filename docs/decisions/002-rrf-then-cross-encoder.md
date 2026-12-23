# ADR 002: Reciprocal rank fusion, then a cross-encoder

**Status:** accepted

**Decision.** Fuse keyword and vector results with RRF (k = 60), take the top 30, rerank with
`bge-reranker-v2-m3`, keep 8. Abstain when the best reranked score is below 0.001 (calibrated on the
golden set, see `min_top_score` in `config.py`).

**Why.** RRF needs no score calibration between two very different scorers. The cross-encoder raised MRR from 0.88
to 0.98 on the golden set. Its sigmoid score is a usable "is there an answer at all" signal for abstention.

**Trade-offs.** About 0.5 s p95 on CPU. Tracked as `automind_retrieval_latency_seconds` with an alert at 1.5 s.
