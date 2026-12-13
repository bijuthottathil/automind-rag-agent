"""Postgres trace store: persist runs and spans, and query them for the ops dashboard."""
import json
import logging
from typing import Any

from automind.db import connection

log = logging.getLogger("automind.agentops")


def save_run(run) -> None:
    with connection() as conn, conn.cursor() as cur:
        cur.execute(
            """INSERT INTO agent_runs (run_id, endpoint, user_id, thread_id, question, intent,
                 route, status, error, answer, latency_ms, retrieval_ms, llm_calls,
                 tool_calls, input_tokens, output_tokens, cost_usd, prompt_version,
                 app_version, started_at, ended_at)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
               ON CONFLICT (run_id) DO NOTHING""",
            (run.run_id, run.endpoint, run.user_id, run.thread_id, run.question, run.intent,
             run.route, run.status, run.error, (run.answer or "")[:8000], run.latency_ms,
             run.retrieval_ms, run.llm_calls, run.tool_calls, run.input_tokens,
             run.output_tokens, run.cost_usd, run.prompt_version, run.app_version,
             run.started_at, run.ended_at))
        cur.executemany(
            """INSERT INTO agent_spans (span_id, run_id, parent_id, name, kind, status, error,
                 latency_ms, input_tokens, output_tokens, cost_usd, attributes, started_at)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING""",
            [(s.span_id, run.run_id, s.parent_id, s.name, s.kind, s.status, s.error,
              s.latency_ms, s.input_tokens, s.output_tokens, s.cost_usd,
              json.dumps(s.attributes, default=str), s.started_at) for s in run.spans])
        conn.commit()


def _rows(cur) -> list[dict[str, Any]]:
    cols = [c.name for c in cur.description]
    return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]


def list_runs(limit: int = 50, status: str | None = None) -> list[dict]:
    with connection() as conn, conn.cursor() as cur:
        cur.execute(
            """SELECT run_id, endpoint, started_at, question, intent, route, status, error,
                      latency_ms, retrieval_ms, llm_calls, tool_calls, input_tokens,
                      output_tokens, cost_usd
               FROM agent_runs WHERE (%(s)s::text IS NULL OR status = %(s)s)
               ORDER BY started_at DESC LIMIT %(n)s""", {"s": status, "n": limit})
        return _rows(cur)


def get_run(run_id: str) -> dict | None:
    with connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT * FROM agent_runs WHERE run_id = %s", (run_id,))
        runs = _rows(cur)
        if not runs:
            return None
        cur.execute("SELECT * FROM agent_spans WHERE run_id = %s ORDER BY started_at", (run_id,))
        return {**runs[0], "spans": _rows(cur)}


def summary(window_minutes: int = 60) -> dict:
    """Operational KPIs for the window: volume, error rate, latency percentiles, tokens, cost."""
    with connection() as conn, conn.cursor() as cur:
        w = {"w": f"{int(window_minutes)} minutes"}
        cur.execute(
            """SELECT count(*) AS requests,
                      avg((status = 'error')::int) AS error_rate,
                      avg((status = 'abstained')::int) AS abstain_rate,
                      percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms) AS p50_latency_ms,
                      percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95_latency_ms,
                      avg(retrieval_ms) AS avg_retrieval_ms,
                      avg(input_tokens + output_tokens) AS avg_tokens,
                      avg(cost_usd) AS avg_cost_usd, sum(cost_usd) AS total_cost_usd
               FROM agent_runs WHERE started_at > now() - %(w)s::interval""", w)
        kpis = _rows(cur)[0]
        cur.execute(
            """SELECT coalesce(route, 'none') AS route, count(*) AS requests,
                      percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95_latency_ms,
                      avg(cost_usd) AS avg_cost_usd, avg((status = 'error')::int) AS error_rate
               FROM agent_runs WHERE started_at > now() - %(w)s::interval
               GROUP BY 1 ORDER BY 2 DESC""", w)
        by_route = _rows(cur)
        cur.execute(
            """SELECT name, kind, count(*) AS calls, avg(latency_ms) AS avg_ms,
                      percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95_ms,
                      sum((status = 'error')::int) AS errors
               FROM agent_spans WHERE started_at > now() - %(w)s::interval
               GROUP BY 1, 2 ORDER BY p95_ms DESC LIMIT 15""", w)
        steps = _rows(cur)
        cur.execute(
            """SELECT error, count(*) AS n, max(started_at) AS last_seen FROM agent_runs
               WHERE status = 'error' AND started_at > now() - %(w)s::interval
               GROUP BY 1 ORDER BY 2 DESC LIMIT 10""", w)
        errors = _rows(cur)
    return {"window_minutes": window_minutes, "kpis": kpis, "by_route": by_route,
            "slowest_steps": steps, "top_errors": errors}
