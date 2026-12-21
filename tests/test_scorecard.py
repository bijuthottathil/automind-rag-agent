import scorecard
from scorecard import assess, changes, control_result, p95_upper, questions_needed, wilson

THRESHOLDS = {"gates": {"sql_f1": 0.9, "answer_correctness": 0.8},
              "ceilings": {"error_rate": 0.02, "p95_latency_s": 12.0,
                           "cost_per_request_usd": 0.03}}


def make(n, f1=1.0, judged=None, cost=0.001):
    rows = [{"id": f"q{i}", "question": "<b>q</b>", "error": None, "latency_ms": 1000.0,
             "cost_usd": cost, "sql_f1": f1,
             "answer_correctness": 1.0 if judged is None or i < judged else None}
            for i in range(n)]
    golden = {r["id"]: {"category": "inventory", "expected_sources": [], "expected_contexts": [],
                        "expected_citations": [], "should_abstain": False} for r in rows}
    return {"name": "t", "date": "d", "n": n, "rows": rows,
            "scores": {"p95_latency_s": 1.0, "sql_f1": f1}}, golden


def statuses(report, golden):
    return {r["metric"]: r["status"] for r in assess(report, golden, THRESHOLDS)}


def test_questions_needed_is_the_exact_boundary():
    for gate in (0.8, 0.85, 0.9, 0.98):
        n = questions_needed(gate)
        assert wilson(1.0, n)[0] >= gate > wilson(1.0, n - 1)[0]


def test_perfect_score_needs_enough_questions():
    assert statuses(*make(5))["sql_f1"] == "UNPROVEN"
    assert statuses(*make(35))["sql_f1"] == "PROVEN"
    assert statuses(*make(35, f1=0.5))["sql_f1"] == "FAIL"


def test_missing_scores_are_never_a_pass():
    assert statuses(*make(40, judged=39))["answer_correctness"] == "INCOMPLETE"
    assert statuses(*make(40, judged=0))["answer_correctness"] == "NOT MEASURED"
    assert statuses(*make(40, cost=0.0))["cost_per_request_usd"] == "NOT MEASURED"


def test_p95_bound_needs_72_samples():
    assert p95_upper([1.0] * 71) is None
    assert p95_upper([1.0] * 72) == 1.0


def test_changes_and_control():
    good, _ = make(3)
    bad, _ = make(3, f1=0.5)
    assert len(changes(good, bad)) == 3 and changes(good, good) == []
    assert control_result(bad, THRESHOLDS) == ["sql_f1"]
    assert control_result(good, THRESHOLDS) == []


def test_page_escapes_report_text():
    good, golden = make(3)
    bad, _ = make(3, f1=0.5)
    res = assess(bad, golden, THRESHOLDS)
    out = scorecard.page(bad, golden, res, changes(good, bad), good, None, [], None, THRESHOLDS)
    assert "&lt;b&gt;q" in out and "<b>q</b>" not in out and "{{" not in out
