"""Run the experiment ladder (evals/experiments.yaml) on the golden set's retrieval questions.

Retrieval metrics need no LLM, so this runs on every PR. Each rung is logged to MLflow as its
own run (params = settings, metrics = scores) and the comparison table goes to
evals/reports/ladder.md.

Usage:
  python evals/retrieval_ladder.py                 # all rungs that need no LLM
  python evals/retrieval_ladder.py --with-llm      # include query rewrite (needs credentials)
  python evals/retrieval_ladder.py --router        # metadata filters use the live LLM router

Without --router the doc-type filter uses the golden item's labelled intent ("oracle intent");
model and stock filters always come from the question text. Router accuracy is measured
separately in evals/run_eval.py.
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
from metrics import (  # noqa: E402
    context_precision,
    context_recall,
    hit_rate,
    p95,
    percentile,
    reciprocal_rank,
    sql_f1,
)

RETRIEVAL_CATEGORIES = {"vehicle_research", "warranty_policy", "comparison", "reviews"}


def apply_settings(overrides: dict) -> None:
    from automind import config, db

    for k, v in overrides.items():
        os.environ[k.upper()] = str(v).lower() if isinstance(v, bool) else str(v)
    config.get_settings.cache_clear()
    try:
        db.pool().close()
    except Exception:  # noqa: BLE001
        pass
    db.pool.cache_clear()


def classify(question: str) -> str:
    from automind.agents.graph import router

    return router({"question": question, "messages": []})["intent"]


def run_rung(items: list[dict], use_router: bool) -> tuple[dict, list[dict]]:
    from automind.retrieval.pipeline import filters_for, retrieve

    rows, lat = [], []
    for it in items:
        intent = classify(it["question"]) if use_router else it["category"]
        t0 = time.perf_counter()
        _, hits = retrieve(it["question"], filters_for(it["question"], intent))
        lat.append((time.perf_counter() - t0) * 1000)
        ctx = [h.text for h in hits]
        rows.append({
            "id": it["id"], "category": it["category"],
            "context_precision": context_precision([h.source for h in hits],
                                                   it["expected_sources"]),
            "context_recall": context_recall(it["expected_contexts"], ctx),
            "hit_rate_at_5": hit_rate(it["expected_contexts"], ctx, 5),
            "mrr": reciprocal_rank(it["expected_contexts"], ctx),
            "retrieved": [f"{h.source} {h.locator}" for h in hits[:5]],
        })

    def mean(key, rs=rows):
        v = [r[key] for r in rs if r[key] is not None]
        return round(statistics.mean(v), 3) if v else None

    scores = {k: mean(k) for k in ("context_precision", "context_recall", "hit_rate_at_5", "mrr")}
    cats = sorted({r["category"] for r in rows})
    scores["min_category_recall"] = min(
        mean("context_recall", [r for r in rows if r["category"] == c]) or 0 for c in cats)
    scores |= {"retrieval_p50_ms": round(percentile(lat, 0.5), 1),
               "retrieval_p95_ms": round(p95(lat), 1)}
    for cat in sorted({r["category"] for r in rows}):
        sub = [r for r in rows if r["category"] == cat]
        scores[f"recall_{cat}"] = mean("context_recall", sub)
    return scores, rows


def sql_layer_check(items: list[dict]) -> float:
    """The SQL builder must return exactly the expected vehicles for the labelled filter."""
    from automind.sql.inventory import InventoryFilter, search_inventory

    f1s = [sql_f1([r["stock_id"] for r in search_inventory(
        InventoryFilter(**it["expected_filter"], limit=50))], it["expected_stock_ids"])
        for it in items]
    return round(statistics.mean(f1s), 3)


GATED = ("context_precision", "context_recall", "hit_rate_at_5", "min_category_recall")
PROGRESS = HERE / "reports" / "progress.json"


def log_mlflow(mlflow, name: str, settings: dict, scores: dict, rows: list, n: int,
               router: bool) -> None:
    if not mlflow:
        return
    with mlflow.start_run(run_name=name):
        mlflow.log_params({**settings, "items": n,
                           "intent_source": "router" if router else "oracle"})
        mlflow.log_metrics({k: v for k, v in scores.items() if v is not None})
        mlflow.log_dict({"rows": rows}, "rows.json")


def scorecard(step: int, rung: dict, scores: dict, rows: list, ladder: list) -> str:
    """One step against the gates: change since the last run, and the worst questions."""
    gates = yaml.safe_load((HERE / "thresholds.yaml").read_text())["gates"]
    history = json.loads(PROGRESS.read_text()) if PROGRESS.exists() else []
    prev = history[-1] if history else None
    out = [f"\n=== Step {step}: {rung['name']} ===", rung["description"], ""]
    out.append(f"{'metric':22s} {'score':>7s} {'gate':>6s}  result   change")
    for k in (*GATED, "mrr"):
        v, g = scores[k], gates.get(k)
        res = ("PASS" if v >= g else "FAIL") if g is not None else "    "
        d = f"{v - prev['scores'][k]:+.3f} vs step {prev['step']}" if prev else ""
        out.append(f"{k:22s} {v:7.3f} {g if g is not None else '':>6}  {res:6s}   {d}")
    out.append(f"{'retrieval_p95_ms':22s} {scores['retrieval_p95_ms']:7.1f}")
    out += ["", "Recall by category: " + ", ".join(
        f"{k.removeprefix('recall_')} {v}" for k, v in scores.items() if k.startswith("recall_"))]
    worst = sorted(rows, key=lambda r: (r["context_recall"] or 0, r["context_precision"] or 0))[:5]
    out += ["", "Worst questions (what came back in the top 5):"]
    for r in worst:
        out.append(f"  {r['id']} [{r['category']}] recall {r['context_recall']:.2f} "
                   f"precision {r['context_precision']:.2f}")
        out += [f"      {x}" for x in r["retrieved"][:3]]
    failed = [k for k in GATED if scores[k] < gates[k]]
    out.append("")
    out.append(f"GATES: FAILED ({', '.join(failed)})" if failed else "GATES: all passed")
    if step + 1 < len(ladder):
        nxt = ladder[step + 1]
        out.append(f"Next: make improve STEP={step + 1}  ->  {nxt['description']}")
        out.append(f"      why: {nxt.get('why', '')}")
    history = [h for h in history if h["step"] < step] + [
        {"step": step, "name": rung["name"], "scores": scores}]
    PROGRESS.write_text(json.dumps(history, indent=2))
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-llm", action="store_true")
    ap.add_argument("--router", action="store_true")
    ap.add_argument("--gate", action="store_true", help="exit 1 if the final rung misses a gate")
    ap.add_argument("--skip-slow", action="store_true",
                    help="leave out steps marked slow (the CPU reranker); gate the last one run")
    ap.add_argument("--step", type=int, help="apply steps 0..N and score only step N (scorecard)")
    args = ap.parse_args()

    golden = [json.loads(x) for x in (HERE / "golden.jsonl").read_text().splitlines() if x]
    items = [g for g in golden if g["category"] in RETRIEVAL_CATEGORIES and g["expected_contexts"]]
    inventory = [g for g in golden if g["category"] == "inventory"]
    ladder = yaml.safe_load((HERE / "experiments.yaml").read_text())["experiments"]

    mlflow = None
    try:
        import mlflow as _m

        from automind.config import get_settings
        if not os.getenv("MLFLOW_TRACKING_URI"):
            os.environ.pop("MLFLOW_TRACKING_URI", None)     # an empty variable would hide .env's
        _m.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI")
                            or get_settings().mlflow_tracking_uri
                            or f"sqlite:///{HERE / 'reports' / 'mlflow.db'}")
        _m.set_experiment("automind-retrieval-ladder")
        mlflow = _m
    except ImportError:
        print("mlflow not installed: results go to evals/reports only")

    if args.step is not None:
        if not 0 <= args.step < len(ladder):
            sys.exit(f"--step must be 0..{len(ladder) - 1}")
        rung = ladder[args.step]
        if rung.get("needs_llm") and not args.with_llm:
            sys.exit(f"{rung['name']} calls Claude: add --with-llm (needs Anthropic credentials)")
        if args.step == 0 and PROGRESS.exists():
            PROGRESS.unlink()                       # a new baseline starts a new story
        settings: dict = {}
        for r in ladder[: args.step + 1]:
            settings |= r["settings"]
        apply_settings(settings)
        scores, rows = run_rung(items, args.router)
        log_mlflow(mlflow, rung["name"], settings, scores, rows, len(items), args.router)
        print(scorecard(args.step, rung, scores, rows, ladder))
        return 0

    settings = {}
    results = []
    for rung in ladder:
        settings = {**settings, **rung["settings"]}
        if rung.get("needs_llm") and not args.with_llm:
            results.append({"name": rung["name"], "description": rung["description"],
                            "skipped": "needs LLM credentials (--with-llm)"})
            continue
        if rung.get("slow") and args.skip_slow:
            results.append({"name": rung["name"], "description": rung["description"],
                            "skipped": "slow on CPU (--skip-slow)"})
            continue
        apply_settings(settings)
        print(f"== {rung['name']}: {rung['description']}", flush=True)
        scores, rows = run_rung(items, args.router)
        print(json.dumps(scores), flush=True)
        results.append({"name": rung["name"], "description": rung["description"],
                        "settings": dict(settings), "scores": scores, "rows": rows})
        log_mlflow(mlflow, rung["name"], settings, scores, rows, len(items), args.router)

    sql_score = sql_layer_check(inventory)
    out = {"items": len(items), "inventory_items": len(inventory),
           "sql_f1_labelled_filter": sql_score, "rungs": results}
    (HERE / "reports" / "ladder.json").write_text(json.dumps(out, indent=2, default=str))
    (HERE / "reports" / "ladder.md").write_text(render(out))
    print(render(out))
    return check_gates(results, sql_score) if args.gate else 0


def check_gates(results: list[dict], sql_score: float) -> int:
    gates = yaml.safe_load((HERE / "thresholds.yaml").read_text())["gates"]
    final = [r for r in results if "scores" in r][-1]["scores"]
    failed = [f"{k} {final[k]} < {gates[k]}" for k in GATED if final[k] < gates[k]]
    if sql_score < gates["sql_f1"]:
        failed.append(f"sql_f1 {sql_score} < {gates['sql_f1']}")
    name = [r for r in results if "scores" in r][-1]["name"]
    print(f"GATES on {name}:", "FAILED " + "; ".join(failed) if failed else "passed")
    return 1 if failed else 0


def render(out: dict) -> str:
    cols = ["context_precision", "context_recall", "hit_rate_at_5", "min_category_recall", "mrr",
            "retrieval_p95_ms"]
    lines = [f"Retrieval ladder on {out['items']} golden questions with reference passages.",
             "", "| Rung | Change | " + " | ".join(cols) + " |",
             "|---|---|" + "---|" * len(cols)]
    for r in out["rungs"]:
        if "skipped" in r:
            lines.append(f"| {r['name']} | {r['description']} | " +
                         " | ".join(["skipped"] * len(cols)) + " |")
        else:
            lines.append(f"| {r['name']} | {r['description']} | " +
                         " | ".join(str(r["scores"][c]) for c in cols) + " |")
    lines += ["", f"SQL layer: F1 {out['sql_f1_labelled_filter']} on {out['inventory_items']} "
              "inventory questions with labelled filters."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
