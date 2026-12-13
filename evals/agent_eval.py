"""Agent evaluation with DeepEval: routing, tool use, faithfulness and dealership precision.

Usage: python evals/agent_eval.py [--limit N]
Gates are in thresholds.yaml under agent_gates.
"""
import argparse
import json
import statistics
import sys
import uuid
from pathlib import Path

import yaml
from deepeval.metrics import FaithfulnessMetric, GEval, ToolCorrectnessMetric
from deepeval.models import AnthropicModel
from deepeval.test_case import LLMTestCase, LLMTestCaseParams, ToolCall
from langchain_core.messages import HumanMessage

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
from metrics import facts_found  # noqa: E402

from automind.agents.graph import build_graph  # noqa: E402
from automind.config import get_settings  # noqa: E402


def run_case(graph, item: dict) -> tuple[dict, LLMTestCase]:
    route, tools, evidence, answer = "", [], [], ""
    user = f"eval-{uuid.uuid4().hex[:8]}"   # fresh user per case: no memory carries over
    for update in graph.stream({"messages": [HumanMessage(item["question"])], "user_id": user},
                               {"configurable": {"thread_id": str(uuid.uuid4())},
                                "recursion_limit": 40}, stream_mode="updates"):
        for _, delta in update.items():
            delta = delta or {}
            route = delta.get("route", route)
            answer = delta.get("answer", answer)
            for f in delta.get("findings", []):
                tools += f["tools_used"]
                evidence.append(f["notes"])
    case = LLMTestCase(
        input=item["question"], actual_output=answer, retrieval_context=evidence or None,
        tools_called=[ToolCall(name=t) for t in dict.fromkeys(tools)],
        expected_tools=[ToolCall(name=t) for t in item["expected_tools"]])
    return {"id": item["id"], "route": route, "route_ok": route == item["expected_route"],
            "tools": tools, "facts_ok": facts_found(answer, item.get("expected_facts", {}))}, case


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    s = get_settings()
    if s.llm_provider == "ollama":
        from deepeval.models import OllamaModel

        from automind.config import model_for
        judge = OllamaModel(model=model_for("judge"), base_url=s.ollama_base_url)
    else:
        judge = AnthropicModel(model=s.judge_model)
    precision = GEval(
        name="Dealership precision", model=judge, threshold=0.7,
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
        evaluation_steps=[
            "Check prices, payments, mileage, intervals and capacities are exact, with units.",
            "Check each policy statement names the policy it comes from.",
            "Penalize promises (discounts, coverage) that go beyond the cited policy.",
        ])
    tool_metric = ToolCorrectnessMetric(threshold=0.7)
    faith = FaithfulnessMetric(model=judge, threshold=0.8)

    items = [json.loads(x) for x in (HERE / "agent_golden.jsonl").read_text().splitlines() if x]
    items = items[: args.limit] if args.limit else items
    graph = build_graph()
    rows = []
    for item in items:
        row, case = run_case(graph, item)
        if item["expected_route"] == "agentic":
            tool_metric.measure(case)
            row["tool_correctness"] = tool_metric.score
            if case.retrieval_context:
                faith.measure(case)
                row["faithfulness"] = faith.score
        if item["expected_route"] != "out_of_scope":
            precision.measure(case)
            row["dealership_precision"] = precision.score
        rows.append(row)
        print(json.dumps(row))

    def mean(k):
        v = [r[k] for r in rows if r.get(k) is not None]
        return round(statistics.mean(v), 3) if v else None

    scores = {"route_accuracy": mean("route_ok"), "tool_correctness": mean("tool_correctness"),
              "faithfulness": mean("faithfulness"),
              "dealership_precision": mean("dealership_precision"),
              "tool_facts_accuracy": mean("facts_ok")}
    gates = yaml.safe_load((HERE / "thresholds.yaml").read_text())["agent_gates"]
    failed = [k for k, g in gates.items() if scores.get(k) is not None and scores[k] < g]
    (HERE / "reports" / "agent_latest.json").write_text(json.dumps(
        {"scores": scores, "rows": rows}, indent=2))
    print(json.dumps(scores, indent=2), "\nFAILED: " + ", ".join(failed) if failed else "")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
