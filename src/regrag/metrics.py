"""Prometheus metrics, scraped from /metrics and graphed in Grafana."""
from prometheus_client import Counter, Histogram

REQUESTS = Counter("regrag_requests_total", "Requests", ["endpoint", "route"])
LATENCY = Histogram("regrag_latency_seconds", "End-to-end latency", ["endpoint"],
                    buckets=(0.5, 1, 2, 4, 6, 10, 20, 40))
ABSTAINS = Counter("regrag_abstain_total", "Answers that abstained")
TOOL_CALLS = Counter("regrag_tool_calls_total", "Agent tool calls", ["tool"])
VERIFY_FAILS = Counter("regrag_verifier_fail_total", "Drafts the verifier rejected")
FEEDBACK = Counter("regrag_feedback_total", "User feedback", ["rating"])
