# 0003: Route between a fast RAG path and a multi-agent path

**Status:** proposed

## Context
Most questions need one lookup. Comparisons and temperature-log analysis need several lookups and a calculation. Running every question through agents adds cost and latency.

## Decision
A cheap router (Claude Haiku 5.5) picks `rag`, `agentic` or `out_of_scope`. The agent path is a LangGraph plan-and-execute graph with parallel ReAct researchers and a verifier.

## Consequences
- Measure route accuracy, cost and p95 latency per route in `evals/agent_eval.py` and Langfuse.
- A misroute to `rag` gives a thinner answer, not a wrong one, because the abstain gate still applies.
