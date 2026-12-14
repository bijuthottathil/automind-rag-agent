"""Prometheus metrics, scraped from /metrics, graphed in Grafana and alerted on in
deploy/monitoring/alerts.yml."""
from prometheus_client import Counter, Gauge, Histogram

LATENCY_BUCKETS = (0.25, 0.5, 1, 2, 4, 6, 8, 12, 20, 40, 60)
STEP_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16)

REQUESTS = Counter("automind_requests_total", "Requests", ["endpoint", "route", "status"])
LATENCY = Histogram("automind_request_latency_seconds", "End-to-end latency",
                    ["endpoint", "route"], buckets=LATENCY_BUCKETS)
RETRIEVAL_LATENCY = Histogram("automind_retrieval_latency_seconds",
                              "Time spent in vector/keyword retrieval and SQL per request",
                              ["endpoint"], buckets=STEP_BUCKETS)
STEP_LATENCY = Histogram("automind_step_latency_seconds", "Latency per node, tool or LLM call",
                         ["name", "kind"], buckets=STEP_BUCKETS)
STEP_ERRORS = Counter("automind_step_errors_total", "Failed steps", ["name", "kind"])
TOKENS = Counter("automind_tokens_total", "Model tokens", ["model", "direction"])
COST = Counter("automind_cost_usd_total", "Model spend in USD", ["model"])
REQUEST_COST = Histogram("automind_request_cost_usd", "Model spend per request",
                         ["endpoint"], buckets=(0.001, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25))
INTENTS = Counter("automind_intent_total", "Classified intents", ["intent"])
ABSTAINS = Counter("automind_abstain_total", "Answers that abstained")
TOOL_CALLS = Counter("automind_tool_calls_total", "Agent tool calls", ["tool"])
VERIFY_FAILS = Counter("automind_verifier_fail_total", "Drafts the verifier rejected")
FEEDBACK = Counter("automind_feedback_total", "User feedback", ["rating"])
INFLIGHT = Gauge("automind_inflight_requests", "Requests in progress")


def observe_run(run) -> None:
    route = run.route or "none"
    REQUESTS.labels(run.endpoint, route, run.status).inc()
    LATENCY.labels(run.endpoint, route).observe(run.latency_ms / 1000)
    RETRIEVAL_LATENCY.labels(run.endpoint).observe(run.retrieval_ms / 1000)
    REQUEST_COST.labels(run.endpoint).observe(run.cost_usd)
    if run.intent:
        INTENTS.labels(run.intent).inc()
    if run.status == "abstained":
        ABSTAINS.inc()


def observe_span(s) -> None:
    STEP_LATENCY.labels(s.name, s.kind).observe(s.latency_ms / 1000)
    if s.status == "error":
        STEP_ERRORS.labels(s.name, s.kind).inc()
    if s.kind == "tool":
        TOOL_CALLS.labels(s.name).inc()


def observe_llm(model: str, input_tokens: int, output_tokens: int, cost: float) -> None:
    TOKENS.labels(model, "input").inc(input_tokens)
    TOKENS.labels(model, "output").inc(output_tokens)
    COST.labels(model).inc(cost)

# Guardrails and caching (api/main.py)
GUARDRAIL = Counter("automind_guardrail_total", "Guardrail findings and blocks",
                    ["stage", "reason"])          # stage: input | output
CACHE = Counter("automind_answer_cache_total", "Answer cache lookups",
                ["endpoint", "result"])           # result: exact | semantic | miss | skip
