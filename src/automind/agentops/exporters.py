"""Where finished runs go. Each exporter is optional and fails soft.

- JSON log line (always): one line per run, picked up by CloudWatch / Fluent Bit on EKS.
- Postgres trace store (STORE_TRACES): powers /ops endpoints and the ops dashboard.
- Langfuse (LANGFUSE_* keys): trace with one span per step.
- AgentOps (AGENTOPS_API_KEY): session replay; the SDK auto-instruments Anthropic and LangChain.
- MLflow (MLFLOW_TRACING_URI): LangChain/LangGraph autolog traces into the experiment.
"""
import json
import logging
from functools import lru_cache

from automind.config import get_settings

log = logging.getLogger("automind.agentops")


def export(run) -> None:
    s = get_settings()
    log.info(json.dumps({"event": "agent_run", **run.summary()}))
    if s.store_traces:
        try:
            from automind.agentops.store import save_run
            save_run(run)
        except Exception as e:  # noqa: BLE001 - tracing must never fail a request
            log.warning("trace store unavailable: %s", e)
    lf = langfuse()
    if lf:
        try:
            t = lf.trace(id=run.run_id, name=run.endpoint, input=run.question, output=run.answer,
                         user_id=run.user_id, session_id=run.thread_id,
                         metadata=run.summary(), tags=[run.route or "none"])
            for sp in run.spans:
                t.span(id=sp.span_id, parent_observation_id=sp.parent_id, name=sp.name,
                       start_time=sp.started_at, metadata={"kind": sp.kind, **sp.attributes,
                                                           "latency_ms": sp.latency_ms,
                                                           "cost_usd": sp.cost_usd},
                       level="ERROR" if sp.status == "error" else "DEFAULT",
                       status_message=sp.error)
            lf.flush()
        except Exception as e:  # noqa: BLE001
            log.warning("langfuse export failed: %s", e)


@lru_cache
def langfuse():
    s = get_settings()
    if not (s.langfuse_public_key and s.langfuse_secret_key):
        return None
    from langfuse import Langfuse
    return Langfuse(public_key=s.langfuse_public_key, secret_key=s.langfuse_secret_key,
                    host=s.langfuse_host)


@lru_cache
def init_auto_instrumentation() -> list[str]:
    """Call once at process start. Returns the integrations that turned on."""
    s, enabled = get_settings(), []
    if s.agentops_api_key:
        try:
            import agentops
            agentops.init(api_key=s.agentops_api_key, tags=["automind"])
            enabled.append("agentops")
        except Exception as e:  # noqa: BLE001
            log.warning("agentops init failed: %s", e)
    if s.mlflow_tracking_uri:
        try:
            import mlflow
            mlflow.set_tracking_uri(s.mlflow_tracking_uri)
            mlflow.set_experiment(s.mlflow_experiment)
            mlflow.langchain.autolog()
            enabled.append("mlflow")
            from automind import versioning
            if versioning.activate():   # live traces link to this configuration's version
                enabled.append(f"mlflow-model:{versioning.version_name()}")
        except Exception as e:  # noqa: BLE001
            log.warning("mlflow tracing init failed: %s", e)
    return enabled
