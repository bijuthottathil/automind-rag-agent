"""evals/mlflow_eval.py end to end with a fake agent and fake judges: no LLM, no server."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

mlflow = pytest.importorskip("mlflow", minversion="3.0")   # not in the [dev] extra
sys.path.insert(0, str(Path(__file__).parents[1] / "evals"))
import mlflow_eval as me  # noqa: E402

BASE = {"expected_sources": [], "expected_contexts": [], "expected_citations": [],
        "should_abstain": False, "reviewed_by": None, "expected_facts": None}
ITEMS = [
    {**BASE, "id": "a", "category": "inventory", "question": "Trucks?", "expected_route": "sql",
     "expected_answer": "AC-1", "expected_stock_ids": ["AC-1"]},
    {**BASE, "id": "b", "category": "vehicle_research", "question": "Towing?",
     "expected_route": "rag", "expected_answer": "1,500 lb", "expected_sources": ["specs"],
     "expected_contexts": ["tows 1,500 lb"], "expected_citations": ["[Specs]"]},
    {**BASE, "id": "c", "category": "out_of_scope", "question": "Weather?",
     "expected_route": "out_of_scope", "expected_answer": "", "should_abstain": True},
    {**BASE, "id": "d", "category": "vehicle_research", "question": "Crash?",
     "expected_route": "rag", "expected_answer": "x"},
]
STATES = {
    "Trucks?": {"answer": "AC-1", "intent": "inventory", "route": "sql", "stock_ids": ["AC-1"],
                "contexts": ["AC-1 row"]},
    "Towing?": {"answer": "1,500 lb", "intent": "vehicle_research", "route": "rag",
                "contexts": ["It tows 1,500 lb."], "context_sources": ["specs"],
                "citations": ["[Specs]"]},
    "Weather?": {"answer": "Not covered by the sources.", "intent": "out_of_scope",
                 "route": "out_of_scope"},
}


def test_scores_reach_mlflow(tmp_path, monkeypatch):
    before = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    monkeypatch.setenv("MLFLOW_ACTIVE_MODEL_ID", "m-running-version")
    asked = []

    def verdict(value):
        def fake(*, request, name, **kw):
            asked.append((name, request))
            return me.Feedback(name=name, value=value)
        return fake

    monkeypatch.setattr(me.judges, "is_correct", verdict("yes"))
    monkeypatch.setattr(me.judges, "is_grounded", verdict("no"))
    monkeypatch.setattr(me.judges, "is_context_relevant", verdict("yes"))

    @mlflow.trace          # like LangChain autologging: must not add a row to the run
    def judge(*a):
        return SimpleNamespace(faithfulness=1.0, answer_relevancy=0.5, answer_correctness=0.8,
                               reason="r")

    current = me.current_judge(judge)
    try:
        run_id, means, counts, errors = me.run(
            ITEMS, "t", "golden.jsonl", lambda q, **kw: STATES[q], None,
            me.exact_scorers() + me.mlflow_scorers("openai:/fake") + [current], {})
        logged = mlflow.get_run(run_id).data.metrics
    finally:
        mlflow.set_tracking_uri(before)
    assert means["mlflow_correctness"] == 1 and means["mlflow_groundedness"] == 0
    assert means["current_answer_relevancy"] == 0.5
    assert means["sql_f1"] == means["context_recall"] == means["citation_accuracy"] == 1
    assert means["abstention_ok"] == 1
    # Only what applies is counted: judges skip the off-topic question and the crash,
    # while the crash still costs routing a point.
    assert counts["mlflow_correctness"] == counts["current_faithfulness"] == 2
    assert counts["sql_f1"] == counts["abstention_ok"] == 1
    assert means["route_ok"] == 0.75
    assert {q for _, q in asked} == {"Trucks?", "Towing?"}
    assert errors == logged["failed_answers"] == 1


def test_judge_uri_follows_the_eval_settings(monkeypatch):
    s = SimpleNamespace(eval_provider="", eval_api_key="", eval_base_url="", openai_api_key="k",
                        openai_base_url="", anthropic_api_key="")
    monkeypatch.setenv("OPENAI_API_KEY", "old")
    monkeypatch.setattr(me, "get_settings", lambda: s)
    monkeypatch.setattr(me, "model_for", lambda role: "m")
    monkeypatch.setattr(me, "provider_for", lambda role: "openai")
    assert me.judge_uri() == "openai:/m" and me.os.environ["OPENAI_API_KEY"] == "k"
    monkeypatch.setattr(me, "provider_for", lambda role: "ollama")
    with pytest.raises(SystemExit):
        me.judge_uri()
