# 0002: Fuse keyword and vector results with reciprocal rank fusion

**Status:** proposed

## Context
Keyword and vector scores are on different scales and drift as the corpus changes.

## Decision
Use RRF with k = 60 over the top 30 from each retriever, then rerank.

## Consequences
No score calibration to maintain. Compare against a weighted score blend in the ablation and note the result.
