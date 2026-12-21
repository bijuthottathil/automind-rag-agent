"""End-to-end evaluation of the full agent on the golden set, logged to MLflow.

For every golden question the LangGraph agent runs inside an AgentOps run, so the report has
quality and operations side by side:

  Routing       intent_accuracy, route_accuracy
  Retrieval     context_precision, context_recall
  Generation    faithfulness, answer_relevancy, answer_correctness (Claude judge),
                citation_accuracy, abstention_accuracy, sql_f1, facts_accuracy
  Operational   p50/p95 latency, retrieval latency, tokens and cost per request, error rate

Usage:
  python evals/run_eval.py --limit 30          # quick check (stratified sample)
  python evals/run_eval.py                     # full golden set (release evidence)
  python evals/run_eval.py --no-judge          # skip LLM-judged metrics
Exit code 1 if any gate in thresholds.yaml fails.
"""
import argparse
import json
import os
import statistics
import sys
import uuid
from datetime import date
from pathlib import Path

import yaml

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
from metrics import (  # noqa: E402
    abstention_correct,
    citation_accuracy,
    context_precision,
    context_recall,
    facts_found,
    p95,
    percentile,
    sql_f1,
)

from automind import versioning  # noqa: E402
from automind.agentops import start_run  # noqa: E402
from automind.agents.graph import ask, build_graph  # noqa: E402
from automind.config import get_settings, model_for  # noqa: E402
from automind.generation.prompts import PROMPT_VERSION  # noqa: E402


def stratified(items: list[dict], limit: int | None) -> list[dict]:
    if not limit or limit >= len(items):
        return items
    by: dict[str, list] = {}
    for it in items:
        by.setdefault(it["category"], []).append(it)
    out, i = [], 0
    while len(out) < limit:
        for cat in sorted(by):
            if i < len(by[cat]) and len(out) < limit:
                out.append(by[cat][i])
        i += 1
    return out


def _judge_prompt() -> str:
    from judge import JUDGE_PROMPT
    return JUDGE_PROMPT


def evaluate(item: dict, graph, use_judge: bool) -> dict:
    state, error = {}, None
    # A fresh user per question, like the fresh thread: long-term memories saved by one question
    # must not steer the next (q078 once routed to the agent on facts saved by q075).
    user = f"eval-{uuid.uuid4().hex[:8]}"
    try:
        with start_run("eval", item["question"], user_id=user, prompt_version=PROMPT_VERSION,
                       app_version=versioning.version_name()) as run:
            state = ask(item["question"], thread_id=str(uuid.uuid4()), user_id=user, graph=graph)
            run.answer = state.get("answer", "")
            run.status = "abstained" if state.get("abstained") else "ok"
    except Exception as e:  # noqa: BLE001 - errors are a metric, not a crash
        error = f"{type(e).__name__}: {e}"
    answer = state.get("answer", "")
    cat = item["category"]
    row = {"id": item["id"], "category": cat, "question": item["question"], "answer": answer,
           "error": error, "intent": state.get("intent"), "route": state.get("route"),
           "intent_ok": float(state.get("intent") == cat) if not error else 0.0,
           "route_ok": float(state.get("route") == item["expected_route"]) if not error else 0.0,
           **{k: v for k, v in run.summary().items()
              if k in ("latency_ms", "retrieval_ms", "input_tokens", "output_tokens",
                       "cost_usd", "llm_calls", "tool_calls")}}
    contexts = state.get("contexts", [])
    # Nothing retrieved when documents were expected scores 0, it does not drop out of the average
    row["context_precision"] = context_precision(state.get("context_sources", []),
                                                 item["expected_sources"])
    row["context_recall"] = context_recall(item["expected_contexts"], contexts)
    row["citation_accuracy"] = (citation_accuracy(state.get("citations", []),
                                                  item["expected_citations"])
                                if item["expected_citations"] else None)
    row["abstention_ok"] = abstention_correct(answer, item["should_abstain"]) \
        if cat in ("out_of_scope",) or item["should_abstain"] else None
    row["sql_f1"] = (sql_f1(state.get("stock_ids", []), item["expected_stock_ids"])
                     if cat == "inventory" else None)
    row["facts_ok"] = facts_found(answer, item.get("expected_facts", {}))
    if use_judge and not error and cat != "out_of_scope":
        try:
            from judge import judge
            s = judge(item["question"], answer, contexts, item["expected_answer"])
            row |= {"faithfulness": s.faithfulness, "answer_relevancy": s.answer_relevancy,
                    "answer_correctness": s.answer_correctness, "judge_reason": s.reason}
        except Exception as e:  # noqa: BLE001
            row["judge_error"] = str(e)
    return row


def summarize(rows: list[dict]) -> dict:
    def mean(k):
        v = [r[k] for r in rows if r.get(k) is not None]
        return round(statistics.mean(v), 3) if v else None

    lat = [r["latency_ms"] for r in rows]
    return {
        "intent_accuracy": mean("intent_ok"), "route_accuracy": mean("route_ok"),
        "context_precision": mean("context_precision"), "context_recall": mean("context_recall"),
        "faithfulness": mean("faithfulness"), "answer_relevancy": mean("answer_relevancy"),
        "answer_correctness": mean("answer_correctness"),
        "citation_accuracy": mean("citation_accuracy"),
        "abstention_accuracy": mean("abstention_ok"), "sql_f1": mean("sql_f1"),
        "facts_accuracy": mean("facts_ok"),
        "p50_latency_s": round(percentile(lat, 0.5) / 1000, 2),
        "p95_latency_s": round(p95(lat) / 1000, 2),
        "retrieval_latency_ms": mean("retrieval_ms"),
        "tokens_per_request": round(statistics.mean(
            r["input_tokens"] + r["output_tokens"] for r in rows), 1),
        "cost_per_request_usd": round(statistics.mean(r["cost_usd"] for r in rows), 5),
        "error_rate": round(sum(bool(r["error"]) for r in rows) / len(rows), 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--name", default="e2e")
    ap.add_argument("--golden", type=Path, default=HERE / "golden.jsonl",
                    help="golden set to score against (evals/golden_broken.jsonl must FAIL)")
    ap.add_argument("--no-register", action="store_true",
                    help="log the run but never register a version (held-out and control sets)")
    args = ap.parse_args()

    golden = [json.loads(x) for x in args.golden.read_text().splitlines() if x]
    items = stratified(golden, args.limit)
    graph = build_graph()
    rows = []
    for it in items:
        row = evaluate(it, graph, not args.no_judge)
        rows.append(row)
        print(json.dumps({k: row[k] for k in ("id", "intent", "route", "latency_ms", "error")}),
              flush=True)
    scores = summarize(rows)
    by_cat = {c: summarize([r for r in rows if r["category"] == c])
              for c in sorted({r["category"] for r in rows})}
    report = {"date": date.today().isoformat(), "name": args.name, "n": len(rows),
              "meta": {"app_version": versioning.version_name(),
                       "git_commit": versioning.git_commit(), "golden": args.golden.name,
                       "generation_model": model_for("generation"),
                       "judge_model": None if args.no_judge else model_for("eval"),
                       "judge_prompt": None if args.no_judge else _judge_prompt()},
              "scores": scores, "by_category": by_cat, "rows": rows}
    out = HERE / "reports" / f"{date.today().isoformat()}-{args.name}.json"
    if out.exists():   # a second run today keeps the first as .prev.json
        out.replace(out.with_suffix(".prev.json"))
    out.write_text(json.dumps(report, indent=2, default=str))

    gates = yaml.safe_load((HERE / "thresholds.yaml").read_text())
    failed, lines = [], [f"{'metric':<24}{'score':>10}{'gate':>10}"]
    for k, v in scores.items():
        g, cap = gates["gates"].get(k), gates.get("ceilings", {}).get(k)
        bad = (g is not None and v is not None and v < g) or (cap is not None and v > cap)
        failed += [k] if bad else []
        lines.append(f"{k:<24}{str(v):>10}{str(g if g is not None else cap or '-'):>10}"
                     f"{'  FAIL' if bad else ''}")

    registry_note = log_to_mlflow(args.name, rows, scores, report, passed=not failed,
                                  register=not args.no_register)
    print("\n".join(lines))
    print(f"report: {out}")
    if registry_note:
        print(registry_note)
    return 1 if failed else 0


def log_to_mlflow(name: str, rows: list, scores: dict, report: dict, passed: bool,
                  register: bool = True) -> str:
    """Log the run, link its metrics to this configuration's version (a LoggedModel) and, when
    every gate passed, register that version as "automind" with the alias "candidate".
    MLflow problems are reported, never allowed to change the eval's result."""
    try:
        import mlflow

        from automind import versioning

        # Shell variable, then .env (the same server the app traces to), then the local file
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI")
                                or get_settings().mlflow_tracking_uri
                                or f"sqlite:///{HERE / 'reports' / 'mlflow.db'}")
        model_id = versioning.activate()
        app_version = versioning.version_name()
        mlflow.set_experiment("automind-e2e")
        s = get_settings()
        with mlflow.start_run(run_name=name):
            mlflow.log_params({"llm_provider": s.llm_provider,
                               "generation_model": model_for("generation"),
                               "router_model": model_for("router"),
                               "judge_model": model_for("eval"),
                               "prompt_version": PROMPT_VERSION, "app_version": app_version,
                               "use_reranker": s.use_reranker, "use_rewrite": s.use_rewrite,
                               "use_metadata_filters": s.use_metadata_filters, "n": len(rows)})
            mlflow.log_metrics({k: v for k, v in scores.items() if v is not None},
                               model_id=model_id)
            mlflow.log_dict(report, "report.json")
        if not model_id:
            return "mlflow: no model version (see warning above)"
        if not register:
            return f"mlflow: logged as '{name}'; not registered (--no-register)"
        if not passed:
            return f"mlflow: {app_version} not registered (gates failed)"
        number = versioning.register(model_id, scores)
        return (f"mlflow: registered {app_version} as '{versioning.REGISTERED_NAME}' "
                f"version {number}, alias '{versioning.CANDIDATE}'" if number
                else "mlflow: registration failed (see warning above)")
    except ImportError:
        return ""
    except Exception as e:  # noqa: BLE001
        return f"mlflow: logging failed: {type(e).__name__}: {e}"


if __name__ == "__main__":
    sys.exit(main())
