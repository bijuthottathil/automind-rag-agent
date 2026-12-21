"""Release scorecard: does an eval report contain enough evidence to pass its gates?

run_eval.py compares averages with thresholds.yaml. This reads the report it wrote (no LLM, no
database) and asks how strong that evidence is:

  FAIL          the score misses the gate
  INCOMPLETE    some questions that should have a score do not, so the average hides them
  UNPROVEN      the score meets the gate, but the 95% interval still crosses it
  PROVEN        the whole 95% interval is on the right side of the gate
  NOT MEASURED  a gated metric with no data (run_eval.py lets these through)

Intervals: Wilson on the mean for 0-1 metrics (standard for yes/no scores, conservative for
graded ones), order statistics for p95 latency, bootstrap for cost. They treat questions as a
random sample; the golden set is templated, so real uncertainty is larger than shown.

Usage:
  python evals/scorecard.py                                  # latest report in evals/reports
  python evals/scorecard.py --candidate A.json --baseline B.json --control BROKEN.json
Writes scorecard.html (self-contained) and scorecard.md (for a CI job summary) to --out.
Reports only: the exit code does not depend on the verdicts; run_eval.py is the gate.
"""
import argparse
import html
import json
import math
import random
import statistics
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).parent
Z = 1.96
JUDGED = ("faithfulness", "answer_relevancy", "answer_correctness")
# metric -> (row key, which golden items must have a score)
QUALITY = {
    "intent_accuracy": ("intent_ok", lambda g: True),
    "route_accuracy": ("route_ok", lambda g: True),
    "context_precision": ("context_precision", lambda g: bool(g["expected_sources"])),
    "context_recall": ("context_recall", lambda g: bool(g["expected_contexts"])),
    **{m: (m, lambda g: g["category"] != "out_of_scope") for m in JUDGED},
    "citation_accuracy": ("citation_accuracy", lambda g: bool(g["expected_citations"])),
    "abstention_accuracy": ("abstention_ok", lambda g: g["should_abstain"]),
    "sql_f1": ("sql_f1", lambda g: g["category"] == "inventory"),
}


def wilson(mean: float, n: int) -> tuple[float, float]:
    """95% Wilson interval for a mean of n values in [0, 1]."""
    d = 1 + Z * Z / n
    mid = (mean + Z * Z / (2 * n)) / d
    half = Z * math.sqrt(mean * (1 - mean) / n + Z * Z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def questions_needed(gate: float) -> int:
    """Fewest questions that can prove a floor, even with a perfect score."""
    return math.ceil(round(gate * Z * Z / (1 - gate), 6))


def p95_upper(values: list[float]) -> float | None:
    """Upper 95% bound on p95 from order statistics; None when the sample is too small (n < 72)."""
    v, n, cdf = sorted(values), len(values), 0.0
    for j in range(n):
        cdf += math.comb(n, j) * 0.95**j * 0.05 ** (n - j)
        if cdf >= 0.975:
            return v[j]
    return None


def mean_upper(values: list[float], rounds: int = 2000) -> float:
    rng = random.Random(0)
    means = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(rounds))
    return means[int(0.975 * rounds)]


def assess(report: dict, golden: dict[str, dict], thresholds: dict) -> list[dict]:
    rows, out = report["rows"], []
    for metric, (key, applies) in QUALITY.items():
        gate = thresholds["gates"].get(metric)
        if gate is None:
            continue
        eligible = [r for r in rows if r["id"] in golden and applies(golden[r["id"]])]
        vals = [r[key] for r in eligible if r.get(key) is not None]
        res = {"metric": metric, "gate": gate, "kind": "floor", "n": len(vals),
               "eligible": len(eligible), "need": questions_needed(gate),
               "pool": sum(applies(g) for g in golden.values()),
               "score": None, "low": None, "high": None}
        if vals:
            res["score"] = statistics.mean(vals)
            res["low"], res["high"] = wilson(res["score"], len(vals))
        res["status"] = ("NOT MEASURED" if not vals else "FAIL" if res["score"] < gate
                         else "INCOMPLETE" if len(vals) < len(eligible)
                         else "PROVEN" if res["low"] >= gate else "UNPROVEN")
        out.append(res)
    for metric, cap in thresholds["ceilings"].items():
        n, need = len(rows), None
        if metric == "error_rate":
            score = sum(bool(r["error"]) for r in rows) / n
            high, need = wilson(score, n)[1], questions_needed(1 - cap)
        elif metric == "p95_latency_s":
            lat = [r["latency_ms"] / 1000 for r in rows]
            score, high, need = report["scores"][metric], p95_upper(lat), 72
        else:
            cost = [r["cost_usd"] for r in rows]
            score = statistics.mean(cost) if any(cost) else None   # all zero = unpriced model
            high = mean_upper(cost) if any(cost) else None
        out.append({"metric": metric, "gate": cap, "kind": "ceiling", "n": n, "eligible": n,
                    "need": need, "pool": len(golden), "score": score, "low": None, "high": high,
                    "status": ("NOT MEASURED" if score is None else "FAIL" if score > cap
                               else "PROVEN" if high is not None and high <= cap
                               else "UNPROVEN")})
    return out


def changes(base: dict, cand: dict) -> list[dict]:
    """Every per-question quality score that differs between two runs of the same questions."""
    before, out = {r["id"]: r for r in base["rows"]}, []
    for r in cand["rows"]:
        for metric, (key, _) in QUALITY.items():
            old, new = before.get(r["id"], {}).get(key), r.get(key)
            if old is not None and new is not None and old != new:
                asked = before[r["id"]]["question"]
                note = "" if asked == r["question"] else f' (reworded, was "{asked}")'
                out.append({"id": r["id"], "question": r["question"] + note, "metric": metric,
                            "before": old, "after": new})
    return sorted(out, key=lambda c: c["after"] - c["before"])


def control_result(control: dict, thresholds: dict) -> list[str]:
    """Gates the deliberately broken golden set trips. Empty means the gates cannot be trusted."""
    s = control["scores"]
    return [m for m, g in thresholds["gates"].items() if s.get(m) is not None and s[m] < g]


def load_reports(folder: Path) -> list[tuple[Path, dict]]:
    """run_eval.py reports, oldest first."""
    found = []
    for p in sorted(folder.glob("*.json"), key=lambda p: (p.stat().st_mtime, p.name)):
        d = json.loads(p.read_text())
        if isinstance(d, dict) and {"scores", "rows", "name", "n"} <= d.keys():
            found.append((p, d))
    return found


def fmt(metric: str, v: float | None) -> str:
    if v is None:
        return "–"
    if metric == "cost_per_request_usd":
        return f"${v:.4f}"
    return f"{v:.1f} s" if metric.endswith("_s") else f"{v:.3f}"


def label(metric: str) -> str:
    names = {"p95_latency_s": "p95 latency", "cost_per_request_usd": "Cost per request",
             "sql_f1": "SQL F1"}
    return names.get(metric, metric.replace("_", " ").capitalize())


def interval(r: dict) -> str:
    if r["kind"] == "floor":
        return "–" if r["low"] is None else f"{r['low']:.3f} to {r['high']:.3f}"
    if r["score"] is None:
        return "–"
    return "no upper bound" if r["high"] is None else f"up to {fmt(r['metric'], r['high'])}"


def next_step(r: dict) -> str:
    if r["status"] == "PROVEN":
        return ""
    if r["status"] == "FAIL":
        return "Fix before release"
    if r["status"] == "NOT MEASURED":
        return "No data in this report"
    if r["status"] == "INCOMPLETE":
        return f"{r['eligible'] - r['n']} of {r['eligible']} questions have no score"
    if r["need"] is None or r["n"] >= r["need"]:
        return "Score too close to the gate for this sample"
    short = f"Needs at least {r['need']} questions, has {r['n']}"
    return short + (f"; the golden set has only {r['pool']}" if r["pool"] < r["need"] else "")


def headline(results: list[dict]) -> str:
    count = {s: sum(r["status"] == s for r in results)
             for s in ("FAIL", "NOT MEASURED", "INCOMPLETE", "UNPROVEN", "PROVEN")}
    total = len(results)
    if count["FAIL"]:
        return f"{count['FAIL']} of {total} gates fail"
    if count["PROVEN"] == total:
        return f"All {total} gates pass, with the evidence to prove it"
    missing = f", {count['NOT MEASURED']} not measured" if count["NOT MEASURED"] else ""
    return f"No measured gate fails, but only {count['PROVEN']} of {total} are proven{missing}"


def provenance(report: dict, golden: dict[str, dict]) -> list[tuple[str, str]]:
    m = report.get("meta", {})
    judge, gen = m.get("judge_model"), m.get("generation_model")
    reviewed = sum(bool(g.get("reviewed_by")) for g in golden.values())
    return [
        ("Run", f"{report['name']}, {report['date']}, {report['n']} questions"),
        ("App version", m.get("app_version") or "Not recorded in this report"),
        ("Answer model", gen or "Not recorded in this report"),
        ("Judge model", (judge or "Not recorded in this report")
         + (" (same model grades its own answers)" if judge and judge == gen else "")),
        ("Golden set", f"{len(golden)} questions, {reviewed} reviewed by a person"),
    ]


def run_label(report: dict) -> str:
    """Two runs can share a name, so add what tells them apart."""
    version = report.get("meta", {}).get("app_version")
    return f"{report['name']} ({version or report['date']})"


def markdown(report, golden, results, diff, base, control, tripped) -> str:
    lines = [f"## Eval scorecard: {headline(results)}", "",
             "| Gate | Score | 95% interval | Threshold | Status | Next |",
             "|---|---|---|---|---|---|"]
    for r in results:
        sign = "≥" if r["kind"] == "floor" else "≤"
        lines.append(f"| {label(r['metric'])} | {fmt(r['metric'], r['score'])} | {interval(r)} | "
                     f"{sign} {fmt(r['metric'], r['gate'])} | {r['status']} | {next_step(r)} |")
    lines += ["", *(f"- **{k}:** {v}" for k, v in provenance(report, golden))]
    if base:
        worse = sum(c["after"] < c["before"] for c in diff)
        lines.append(f"- **Against {run_label(base)}:** {worse} scores worse, "
                     f"{len(diff) - worse} better")
    if control:
        lines.append(f"- **Negative control ({control['name']}):** "
                     + (f"caught by {', '.join(tripped)}" if tripped else "NOT CAUGHT"))
    return "\n".join(lines) + "\n"


ICON = {"PROVEN": "✓", "UNPROVEN": "?", "INCOMPLETE": "◐", "FAIL": "✕", "NOT MEASURED": "○"}


def page(report, golden, results, diff, base, control, tripped, ladder, thresholds) -> str:
    e = html.escape
    lo = min([0.5, *(r["low"] for r in results if r["low"] is not None),
              *(r["score"] for r in results if r["kind"] == "floor" and r["score"] is not None)])
    lo = math.floor(lo * 10) / 10

    def x(v: float) -> str:
        return f"{(v - lo) / (1 - lo) * 100:.2f}%"

    def status(r):
        return (f'<b class="st {r["status"].split()[0].lower()}"><i aria-hidden="true">'
                f'{ICON[r["status"]]}</i> {r["status"].capitalize()}</b>')

    gates = ""
    for r in (r for r in results if r["kind"] == "floor"):
        plot = f'<s style="left:{x(r["gate"])}"></s>'
        if r["score"] is not None:
            plot = (f'<u style="left:{x(r["low"])};right:calc(100% - {x(r["high"])})"></u>{plot}'
                    f'<em style="left:{x(r["score"])}"></em>')
        tip = f'{label(r["metric"])}: {fmt(r["metric"], r["score"])}, 95% interval {interval(r)}'
        gates += (f'<div class="gate" title="{e(tip)}"><span>{e(label(r["metric"]))}'
                  f'<small>{fmt(r["metric"], r["score"])} on {r["n"]} questions, '
                  f'gate {r["gate"]:.2f}</small></span><div class="plot">{plot}</div>'
                  f'<span>{status(r)}<small>{e(next_step(r))}</small></span></div>')
    ticks = "".join(f'<span style="left:{x(t / 10)}">{t / 10:.1f}</span>'
                    for t in range(round(lo * 10), 11))
    ops = "".join(
        f'<div><small>{e(label(r["metric"]))}</small>'
        f'<strong>{fmt(r["metric"], r["score"])}</strong>'
        f'<small>Ceiling {fmt(r["metric"], r["gate"])}, 95% bound: {interval(r)}</small>{status(r)}'
        f'<small>{e(next_step(r))}</small></div>' for r in results if r["kind"] == "ceiling")
    facts = "".join(f"<div><dt>{e(k)}</dt><dd>{e(v)}</dd></div>"
                    for k, v in provenance(report, golden))

    body = ""
    if control:
        verdict = ("The gates catch a deliberately broken test set" if tripped
                   else "The gates missed a deliberately broken test set")
        rows = "".join(
            f'<tr><td>{e(label(m))}<td>{fmt(m, report["scores"].get(m))}'
            f'<td>{fmt(m, control["scores"][m])}<td>{thresholds["gates"][m]:.2f}</tr>'
            for m in tripped)
        body += (f'<section><h2>{verdict}</h2><p>{e(control["name"])} ({control["n"]} questions, '
                 f'{e(control["date"])}) scores the app against wrong '
                 'expected answers. A test suite that still passed would be measuring nothing.</p>'
                 '<div class="scroll"><table><thead><tr><th>Gate tripped<th>This run<th>Broken set'
                 f'<th>Gate</tr></thead><tbody>{rows}</tbody></table></div></section>')
    if base:
        worse = sum(c["after"] < c["before"] for c in diff)
        rows = "".join(
            f'<tr><td>{e(c["id"])}<td>{e(c["question"])}<td>{e(label(c["metric"]))}'
            f'<td>{c["before"]:.2f} → {c["after"]:.2f}</tr>' for c in diff)
        table = ('<div class="scroll"><table><thead><tr><th>ID<th>Question<th>Metric<th>Change</tr>'
                 f'</thead><tbody>{rows}</tbody></table></div>') if diff else ""
        body += (f'<section><h2>{worse} question scores got worse, {len(diff) - worse} got better'
                 f'</h2><p>Matched by question ID, compared one by one with {e(run_label(base))}. '
                 f'A single run each, so small changes can be model randomness.</p>'
                 f'{table}</section>')
    if ladder:
        floor = thresholds["gates"]["context_recall"]
        bars = "".join(
            f'<div class="rung" title="{e(g["description"])}"><span>{e(g["name"])}</span><div>'
            f'<i style="width:{g["scores"]["context_recall"] * 100:.1f}%"></i></div>'
            f'<span>{g["scores"]["context_recall"]:.3f}</span><small>{e(g["description"])}. '
            f'Worst category {g["scores"]["min_category_recall"]:.3f}</small></div>'
            for g in ladder["rungs"] if g.get("scores"))
        body += (f'<section><h2>How retrieval got here</h2>'
                 f'<p>Share of expected evidence retrieved, '
                 f'on {ladder["items"]} questions, adding one change at a time. The gate is '
                 f'{floor:.2f} overall and {thresholds["gates"]["min_category_recall"]:.2f} for '
                 f'the worst category.</p>{bars}</section>')
    template = (HERE / "scorecard_template.html").read_text()
    return template.replace("{{headline}}", e(headline(results))).replace(
        "{{facts}}", facts).replace("{{gates}}", gates).replace("{{ticks}}", ticks).replace(
        "{{ops}}", ops).replace("{{body}}", body)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", type=Path, default=HERE / "reports")
    ap.add_argument("--candidate", type=Path, help="report to score (default: the latest)")
    ap.add_argument("--baseline", type=Path, help="earlier report to compare question by question")
    ap.add_argument("--control", type=Path, help="report scored against golden_broken.jsonl")
    ap.add_argument("--out", type=Path, default=HERE / "reports")
    args = ap.parse_args()

    if args.candidate:
        candidate = json.loads(args.candidate.read_text())
    else:
        found = [d for _, d in load_reports(args.reports) if "broken" not in d["name"]]
        if not found:
            sys.exit(f"no eval reports in {args.reports}: run `make eval` first")
        candidate = found[-1]
    base = json.loads(args.baseline.read_text()) if args.baseline else None
    control = json.loads(args.control.read_text()) if args.control else None
    golden = {g["id"]: g for g in map(json.loads, (HERE / "golden.jsonl").read_text().splitlines())}
    thresholds = yaml.safe_load((HERE / "thresholds.yaml").read_text())
    ladder_file = HERE / "reports" / "ladder.json"
    ladder = json.loads(ladder_file.read_text()) if ladder_file.exists() else None

    results = assess(candidate, golden, thresholds)
    diff = changes(base, candidate) if base else []
    tripped = control_result(control, thresholds) if control else []
    args.out.mkdir(parents=True, exist_ok=True)
    md = markdown(candidate, golden, results, diff, base, control, tripped)
    (args.out / "scorecard.md").write_text(md)
    (args.out / "scorecard.html").write_text(
        page(candidate, golden, results, diff, base, control, tripped, ladder, thresholds))
    print(md)
    print(f"wrote {args.out / 'scorecard.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
