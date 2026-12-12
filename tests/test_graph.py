from automind.agents.graph import TAG_RX, after_verify, build_graph, route_for
from automind.agents.state import merge_findings


def test_graph_compiles_with_expected_nodes():
    nodes = set(build_graph().get_graph().nodes)
    assert {"router", "rag", "sql", "planner", "researcher", "analyst", "verifier"} <= nodes


def test_routing_table():
    assert route_for("warranty_policy", False) == "rag"
    assert route_for("vehicle_research", False) == "rag"
    assert route_for("inventory", False) == "sql"
    assert route_for("inventory", True) == "agentic"
    assert route_for("comparison", False) == "agentic"
    assert route_for("reviews", False) == "rag"
    assert route_for("reviews", True) == "agentic"
    assert route_for("out_of_scope", True) == "out_of_scope"


def test_verifier_loop_and_tags():
    assert after_verify({"feedback": "- bad", "attempts": 1}) == "analyst"
    assert after_verify({"feedback": "- bad", "attempts": 2}) == "finalize"
    text = ("Tows 1,500 lb [Honda CR-V Specifications (2023-2025) § 3. Towing and capacity], "
            "AC-1001 [Inventory: AC-1001], [Review stats: honda_crv], [Calculator: out_the_door] "
            "and [Owner Manual, p. 41].")
    assert len(TAG_RX.findall(text)) == 5
    assert merge_findings([{"task": "a"}], []) == []
