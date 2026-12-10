# ADR 005: Own span tracer, with vendor exporters optional

**Status:** accepted

**Decision.** A small tracer (`agentops/tracer.py`) records runs and spans with context variables. Every run goes to
Prometheus and Postgres; Langfuse, the AgentOps SDK and MLflow autologging are optional exporters switched on by
environment variables.

**Why.** Production monitoring must work with no third-party account: latency, errors, tokens and cost per step
are needed for SLO alerts and for the eval harness, which reads the same spans to report operational metrics. The
vendor tools add UIs on top without the app depending on them.

**Trade-offs.** It is not OpenTelemetry. If the platform team standardizes on OTel, the span model maps
directly to OTel spans and an OTLP exporter can be added next to the others.
