# Evaluation: from a weak baseline to a good result

## Golden dataset

`evals/golden.jsonl`: 125 questions written from the dataset's ground truth (`scripts/build_golden.py`),
each with `question`, `expected_answer`, `expected_sources`, `expected_contexts` (verbatim passages),
`expected_citations`, and for inventory questions the `expected_filter` and stock numbers.

| Category | Items |
|---|---|
| vehicle_research | 49 |
| warranty_policy | 25 |
| inventory | 18 |
| comparison | 10 |
| reviews | 11 |
| out_of_scope | 12 |

Plus `agent_golden.jsonl` (15 multi-step questions with the tools and facts expected) and `redteam.jsonl`
(8 prompt and SQL injection attempts). `evals/validate_golden.py` checks every expected passage still exists in
the corpus, so the set can't silently rot when documents change.

## Metrics

| Metric | How | Where |
|---|---|---|
| context_precision | average precision of relevant chunks in the retrieved list | `retrieval_ladder.py`, `run_eval.py` |
| context_recall | share of expected passages found in retrieved chunks | same |
| hit_rate@5, MRR | rank of the first relevant chunk | same |
| faithfulness, answer_relevancy, answer_correctness | Claude Sonnet 5.5 judge, 0–1 with reasons | `run_eval.py` |
| citation_accuracy | cited tags ∩ expected sources, and no tag outside retrieved sources | `run_eval.py` |
| sql_f1 | stock numbers returned vs. expected | both |
| abstention_accuracy | out-of-scope declined, in-scope answered | `run_eval.py` |
| latency p50/p95, retrieval latency, tokens, cost per request, error rate | from AgentOps spans | `run_eval.py` |

Everything is logged to MLflow (`evals/reports/mlflow.db` locally, or `MLFLOW_TRACKING_URI`), one run per rung.

## Start bad, then improve: the experiment ladder

`evals/experiments.yaml` starts from a deliberately naive RAG system, the kind a first prototype ships with:
600-character chunks, one embedding search, top 4, no filters, no review summaries. Each step adds one change and
inherits the ones before it, so every improvement has to show up in the numbers. Retrieval metrics need no LLM.

```bash
make baseline            # step 0: the naive system, scored against the gates -> FAIL
make improve STEP=1      # add step 1, rescore, show the change since the last run
make improve STEP=2      # ...and so on up to STEP=7 (STEP=8 calls Claude: --with-llm)
make ladder              # every step in one table (what CI runs, with --gate)
```

Each run prints a scorecard: every gated metric with PASS/FAIL, the change since the previous step, recall by
category, the five worst questions with what was actually retrieved, and the next step with the reason for it.
Every step is also an MLflow run in the `automind-retrieval-ladder` experiment.

### Baseline scorecard (`make baseline`)

```
context_precision        0.780    0.8  FAIL
context_recall           0.701   0.85  FAIL
hit_rate_at_5            0.717   0.85  FAIL
min_category_recall      0.000    0.8  FAIL
Recall by category: comparison 0.775, reviews 0.0, vehicle_research 0.77, warranty_policy 0.76
GATES: FAILED (context_precision, context_recall, hit_rate_at_5, min_category_recall)
```

The worst questions show why: questions about one car return inspection and history reports for other cars,
because fixed chunks have no title or section and nothing filters by model.

### Step by step (`evals/reports/ladder.md`, 92 questions)

| Step | precision | recall | hit@5 | min category recall | MRR | p95 ms | gates |
|---|---|---|---|---|---|---|---|
| 0 baseline | 0.780 | 0.701 | 0.717 | 0.000 | 0.667 | 17 | FAIL |
| 1 + Postgres full-text, RRF | 0.773 | 0.701 | 0.728 | 0.000 | 0.672 | 18 | FAIL |
| 2 + section-aware chunks | 0.849 | 0.796 | 0.804 | 0.000 | 0.743 | 25 | FAIL |
| 3 + metadata filters | 0.896 | 0.897 | 0.913 | 0.000 | 0.805 | 18 | FAIL (reviews) |
| 4 + review summaries (data fix) | 0.968 | 0.978 | 1.000 | 0.875 | 0.887 | 18 | pass |
| 5 + per-model retrieval | 0.964 | 0.986 | 1.000 | 0.950 | 0.880 | 32 | pass |
| 6 + cross-encoder reranker, top 8 | **0.928** | **0.997** | **1.000** | **0.975** | **0.976** | 530 | pass |
| 7 + Claude query rewrite | needs credentials | | | | | | |

What each step teaches:

- **Step 1, hybrid search, barely moves anything here.** The golden questions use the documents' own wording, so
  dense search already finds them. It stays because exact tokens (stock numbers, trims, "$399") matter in real
  traffic the golden set under-samples. Not every best practice pays off on every dataset; measure.
- **Steps 2 and 3, chunking and filters, do most of the work.** Section chunks carry the car and the policy section
  into the embedding; filters stop a RAV4 question pulling a CR-V spec sheet.
- **Step 3 passes the averaged gates but still fails.** Review questions score 0: "what do owners complain about
  most on the Tucson?" is an aggregation, and no single review answers it. That's why `min_category_recall` is a
  gate: an average can hide a whole broken category.
- **Step 4 is a data fix, not a retrieval trick.** Per-model review summaries built from the reviews table (average
  rating, complaint counts, top praise) take reviews from 0.0 to 1.0.
- **Step 5** gives each car in a comparison its own search, so "CR-V vs RAV4" gets evidence for both
  (comparison recall 0.88 → 0.95).
- **Step 6, the reranker, fixes ordering** (MRR 0.88 → 0.98) at ~0.5 s p95 on CPU. Precision dips because it now
  keeps 8 chunks instead of 4 (more context for the answer, some of it less relevant). That latency/quality
  trade is on the Grafana retrieval panel; a GPU or managed reranker removes most of the latency.
- **Still weak:** q102 (CR-V vs RAV4) keeps some off-topic inspection-report chunks. A next experiment would filter
  by chunk kind per intent.

## Generation and operational metrics

`python evals/run_eval.py` runs the whole agent per question with AgentOps on: judge scores, citation accuracy,
abstention, latency percentiles, tokens and cost per request, error rate. Gates and ceilings are in
`evals/thresholds.yaml`; the run fails CI if any is missed. It needs Anthropic credentials
(`ant auth login`, or `ANTHROPIC_API_KEY`) and costs money, so in CI it runs only on PRs labelled `eval` and
nightly.

## Running it

```bash
make up && make ingest      # Postgres + both chunkings
make ladder                 # retrieval ladder, MLflow logged, no LLM
make eval                   # end-to-end on 30 stratified questions (billed)
mlflow ui --backend-store-uri sqlite:///evals/reports/mlflow.db
```
