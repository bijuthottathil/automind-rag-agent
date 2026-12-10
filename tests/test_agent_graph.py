from regrag.agents.graph import TAG_RX, after_verify, build_graph
from regrag.agents.state import merge_findings


def test_graph_compiles_with_expected_nodes():
    nodes = set(build_graph().get_graph().nodes)
    assert {"router", "rag", "planner", "researcher", "analyst", "verifier"} <= nodes


def test_verifier_loops_once_then_finalizes():
    assert after_verify({"feedback": "- bad cite", "attempts": 1}) == "analyst"
    assert after_verify({"feedback": "- bad cite", "attempts": 2}) == "finalize"
    assert after_verify({"feedback": "", "attempts": 1}) == "finalize"


def test_citation_tag_pattern():
    text = "Keep at 2-8 C [EU GDP 2013/C 343/01, p. 41] and map [WHO TRS 961 Annex 9, pp. 3-4]."
    assert len(TAG_RX.findall(text)) == 2


def test_findings_reset_and_append():
    assert merge_findings([{"task": "a"}], []) == []
    assert len(merge_findings([{"task": "a"}], [{"task": "b"}])) == 2
