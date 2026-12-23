"""The golden questions scored with MLflow's evaluation framework (mlflow.genai.evaluate).

Runs next to run_eval.py and does not replace it: report only, no gates, no version registered.
Every question is answered once by the full agent, then the same answer gets three sets of scores:

  mlflow_*    MLflow's built-in judges: correctness, groundedness, relevance (yes / no)
  current_*   the project's own judge (evals/judge.py), to compare with them (0 to 1)
  the rest    the exact checks from evals/metrics.py, plugged in as custom scorers

Results, question by question: MLflow, experiment "automind-genai-eval", Evaluation runs.

Usage (billed: the agent plus four judge calls per question):
  python evals/mlflow_eval.py                                    # 30 questions
  python evals/mlflow_eval.py --golden evals/golden_broken.jsonl --name broken
  python evals/mlflow_eval.py --limit 3 --no-current-judge
"""
import argparse
import json
import os
import statistics
import sys
import threading
import uuid
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import mlflow  # noqa: E402
from metrics import (  # noqa: E402
    abstention_correct,
    citation_accuracy,
    context_precision,
    context_recall,
    facts_found,
    sql_f1,
)
from mlflow.entities import Feedback, SpanType  # noqa: E402
from mlflow.genai import judges  # noqa: E402
from mlflow.genai.scorers import scorer  # noqa: E402

from automind import versioning  # noqa: E402
from automind.config import get_settings, model_for, provider_for  # noqa: E402

EXPERIMENT = "automind-genai-eval"
STATE = "automind.state"      # root span attribute: what the agent did, read by the scorers
KEPT = ("intent", "route", "citations", "stock_ids", "context_sources", "contexts")


def judge_uri() -> str:
    """The eval judge (EVAL_PROVIDER / EVAL_MODEL, else the app's) as an MLflow model URI."""
    s, provider = get_settings(), provider_for("eval")
    if provider not in ("openai", "anthropic"):
        raise SystemExit(f"MLflow judges need an OpenAI or Anthropic judge, not '{provider}': "
                         "set EVAL_PROVIDER and EVAL_MODEL")
    if provider == "openai":
        own = s.eval_provider == "openai"     # a separate judge endpoint with its own key
        key = (s.eval_api_key if own else "") or s.openai_api_key
        if base := (s.eval_base_url if own else s.openai_base_url):
            os.environ["OPENAI_API_BASE"] = base
        if key:
            os.environ["OPENAI_API_KEY"] = key
    elif s.anthropic_api_key:
        os.environ["ANTHROPIC_API_KEY"] = s.anthropic_api_key
    return f"{provider}:/{model_for('eval')}"


def to_data(items: list[dict]) -> list[dict]:
    """Golden items as an MLflow dataset: the question in, what the scorers read as expectations.
    MLflow rejects None as an expectation, so empty fields are left out."""
    keep = ("id", "category", "should_abstain", "corrupted", "expected_route", "expected_sources",
            "expected_contexts", "expected_citations", "expected_stock_ids", "expected_facts")
    return [{"inputs": {"question": it["question"]},
             "expectations": {**{k: it[k] for k in keep if it.get(k) is not None},
                              "expected_response": it["expected_answer"]}} for it in items]


def make_predict(ask, graph):
    # One question at a time: the reranker shares one GPU model. The judges still run in parallel.
    lock = threading.Lock()

    def predict(question: str) -> str:
        with lock, mlflow.start_span("automind", span_type=SpanType.AGENT) as sp:
            sp.set_inputs({"question": question})
            # Fresh thread and user: nothing remembered from one question may steer the next
            state = ask(question, thread_id=str(uuid.uuid4()),
                        user_id=f"eval-{uuid.uuid4().hex[:8]}", graph=graph)
            sp.set_attribute(STATE, {k: state.get(k) for k in KEPT})
            answer = state.get("answer", "")
            sp.set_outputs(answer)
            return answer
    return predict


def state_of(trace) -> dict:
    for sp in trace.data.spans if trace else []:
        if st := sp.get_attribute(STATE):
            return st
    return {}


def judged(expectations: dict, trace) -> bool:
    """Same rule as run_eval.py: off-topic questions and failed runs are not LLM-judged."""
    return expectations["category"] != "out_of_scope" and bool(state_of(trace))


def exact_scorers() -> list:
    """Exact checks. A failed run scores 0; a check that does not apply returns nothing."""
    @scorer
    def intent_ok(expectations, trace):
        return float(state_of(trace).get("intent") == expectations["category"])

    @scorer
    def route_ok(expectations, trace):
        return float(state_of(trace).get("route") == expectations["expected_route"])

    @scorer(name="context_precision")
    def precision(expectations, trace):
        return context_precision(state_of(trace).get("context_sources") or [],
                                 expectations["expected_sources"])

    @scorer(name="context_recall")
    def recall(expectations, trace):
        return context_recall(expectations["expected_contexts"],
                              state_of(trace).get("contexts") or [])

    @scorer(name="citation_accuracy")
    def citations(expectations, trace):
        if not expectations["expected_citations"]:
            return None
        return citation_accuracy(state_of(trace).get("citations") or [],
                                 expectations["expected_citations"])

    @scorer
    def abstention_ok(outputs, expectations):
        if expectations["category"] != "out_of_scope" and not expectations["should_abstain"]:
            return None
        return abstention_correct(outputs or "", expectations["should_abstain"])

    @scorer(name="sql_f1")
    def inventory(expectations, trace):
        if expectations["category"] != "inventory":
            return None
        return sql_f1(state_of(trace).get("stock_ids") or [], expectations["expected_stock_ids"])

    @scorer
    def facts_ok(outputs, expectations):
        return facts_found(outputs or "", expectations.get("expected_facts") or {})

    return [intent_ok, route_ok, precision, recall, citations, abstention_ok, inventory, facts_ok]


def mlflow_scorers(model: str) -> list:
    """MLflow's built-in judges, with their standard prompts."""
    @scorer
    def mlflow_correctness(inputs, outputs, expectations, trace):
        if not judged(expectations, trace):
            return None
        return judges.is_correct(request=inputs["question"], response=outputs, model=model,
                                 expected_response=expectations["expected_response"],
                                 name="mlflow_correctness")

    @scorer
    def mlflow_groundedness(inputs, outputs, expectations, trace):
        contexts = state_of(trace).get("contexts")
        if not judged(expectations, trace) or not contexts:
            return None
        return judges.is_grounded(request=inputs["question"], response=outputs, model=model,
                                  context=contexts, name="mlflow_groundedness")

    @scorer
    def mlflow_relevance(inputs, outputs, expectations, trace):
        if not judged(expectations, trace):
            return None
        return judges.is_context_relevant(request=inputs["question"], context=outputs, model=model,
                                          name="mlflow_relevance")

    return [mlflow_correctness, mlflow_groundedness, mlflow_relevance]


def current_judge(judge):
    @scorer(name="current_judge")
    def current(inputs, outputs, expectations, trace):
        if not judged(expectations, trace):
            return []
        with mlflow.tracing.context(enabled=False):   # else its LLM call shows up as a question
            s = judge(inputs["question"], outputs, state_of(trace).get("contexts") or [],
                      expectations["expected_response"])
        return [Feedback(name=f"current_{k}", value=getattr(s, k), rationale=s.reason)
                for k in ("faithfulness", "answer_relevancy", "answer_correctness")]
    return current


def as_number(v) -> float | None:
    if isinstance(v, str):
        return {"yes": 1.0, "no": 0.0}.get(v.lower())
    return None if v is None else float(v)


def summarize(traces: list) -> tuple[dict, dict, int]:
    """Mean and count per score, plus how many scores failed. Computed here so that a judge error
    or a check that does not apply is left out of the mean and stays visible in the count."""
    values: dict[str, list[float]] = {}
    errors = 0
    for t in traces:
        for a in t.info.assessments:
            if getattr(a, "feedback", None) is None:
                continue       # an expectation, not a score
            if a.error:
                errors += 1
            elif (n := as_number(a.feedback.value)) is not None:
                values.setdefault(a.name, []).append(n)
    return ({k: round(statistics.mean(v), 3) for k, v in values.items()},
            {k: len(v) for k, v in values.items()}, errors)


PAIRS = [("correctness", "mlflow_correctness", "current_answer_correctness"),
         ("grounded in the sources", "mlflow_groundedness", "current_faithfulness"),
         ("relevance", "mlflow_relevance", "current_answer_relevancy")]


def table(means: dict, counts: dict) -> str:
    out = [f"{'AI judges':<26}{'MLflow':>9}{'current':>9}{'n':>5}"]
    for label, a, b in PAIRS:
        out.append(f"{label:<26}{means.get(a, '-'):>9}{means.get(b, '-'):>9}{counts.get(a, 0):>5}")
    out += ["", f"{'exact checks':<26}{'score':>9}{'':>9}{'n':>5}"]
    judge_names = {x for p in PAIRS for x in p[1:]}
    out += [f"{k:<26}{means[k]:>9}{'':>9}{counts[k]:>5}"
            for k in sorted(means) if k not in judge_names]
    return "\n".join(out)


def run(items: list[dict], name: str, golden: str, ask, graph, scorers: list, params: dict):
    """Evaluate and log one run. Returns (run id, means, counts, errors)."""
    # Set by the app's version tracking; unset here so scores from a broken answer key are never
    # attached to the version that is running.
    os.environ.pop("MLFLOW_ACTIVE_MODEL_ID", None)
    # MLflow would answer the first question twice to check it is traced; it always is (and billed).
    os.environ["MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION"] = "true"
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=name) as r:
        mlflow.log_params({"golden": golden, "n": len(items), **params})
        result = mlflow.genai.evaluate(data=to_data(items), scorers=scorers,
                                       predict_fn=make_predict(ask, graph))
        mlflow.flush_trace_async_logging()
        traces = mlflow.search_traces(run_id=r.info.run_id, max_results=len(items) + 10,
                                      return_type="list")
        means, counts, errors = summarize(traces)
        failed = sum(not any(sp.get_attribute(STATE) for sp in t.data.spans) for t in traces)
        mlflow.log_metrics({"score_errors": errors, "failed_answers": failed})
    assert result.run_id == r.info.run_id
    return r.info.run_id, means, counts, errors + failed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=30,
                    help="questions, sampled per category; 0 = all")
    ap.add_argument("--golden", type=Path, default=HERE / "golden.jsonl")
    ap.add_argument("--name", default="fixed")
    ap.add_argument("--no-current-judge", action="store_true",
                    help="MLflow's judges only (cheaper)")
    args = ap.parse_args()

    from judge import JUDGE_PROMPT, judge
    from run_eval import stratified

    from automind.agents.graph import ask, build_graph

    model = judge_uri()
    s = get_settings()
    uri = os.getenv("MLFLOW_TRACKING_URI") or s.mlflow_tracking_uri
    if not uri:
        raise SystemExit("MLFLOW_TRACKING_URI is not set (scripts/mlflow_local.sh start)")
    mlflow.set_tracking_uri(uri)
    golden = [json.loads(x) for x in args.golden.read_text().splitlines() if x]
    items = stratified(golden, args.limit)
    scorers = exact_scorers() + mlflow_scorers(model)
    if not args.no_current_judge:
        scorers.append(current_judge(judge))
    run_id, means, counts, errors = run(
        items, args.name, args.golden.name, ask, build_graph(), scorers,
        {"app_version": versioning.version_name(), "generation_model": model_for("generation"),
         "judge_model": model, "current_judge_prompt": JUDGE_PROMPT})
    print("\n" + table(means, counts))
    exp = mlflow.get_experiment_by_name(EXPERIMENT).experiment_id
    print(f"\n{uri}/#/experiments/{exp}/evaluation-runs?selectedRunUuid={run_id}")
    if errors:
        print(f"WARNING: {errors} answers or scores failed and are missing from the averages")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
