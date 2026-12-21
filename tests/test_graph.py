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


def test_agentic_answers_report_the_documents_they_retrieved():
    from automind.agents.graph import finalize

    finding = {"task": "t", "notes": "n", "tools_used": []}
    out = finalize({"draft": "d", "findings": [
        {**finding, "passages": [(1, "specs_honda_crv"), (2, "specs_honda_crv")]},
        {**finding, "passages": [(2, "specs_honda_crv"), (3, "specs_toyota_rav4")]}]})
    assert out["context_sources"] == ["specs_honda_crv", "specs_honda_crv", "specs_toyota_rav4"]


def test_researcher_collects_sources_without_showing_them_to_the_model(monkeypatch):
    from langchain_core.messages import AIMessage
    from langgraph.graph import START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode

    from automind.agents import researcher
    from automind.retrieval.hybrid import Hit
    from automind.tools import documents
    from automind.tools.langchain_tools import RESEARCH_TOOLS

    hit = Hit(7, "specs_toyota_rav4", "RAV4 Specs", "spec", "3. Towing", "", "1,500 lb")
    monkeypatch.setattr(documents, "find_documents", lambda *a, **k: [hit])
    call = AIMessage("", tool_calls=[{"name": "search_documents", "args": {"query": "q"},
                                      "id": "1"}])
    g = StateGraph(MessagesState)
    g.add_node("agent", lambda s: {"messages": [call]})
    g.add_node("tools", ToolNode(RESEARCH_TOOLS))
    g.add_node("end", lambda s: {"messages": [AIMessage("done")]})
    g.add_edge(START, "agent")
    g.add_edge("agent", "tools")
    g.add_edge("tools", "end")
    monkeypatch.setattr(researcher, "researcher_graph", lambda: g.compile())
    found = researcher.research("task")
    assert found["passages"] == [(7, "specs_toyota_rav4")]
    assert "1,500 lb" in found["notes"] and "specs_toyota_rav4" not in found["notes"]


ROWS = [{"stock_id": s, "year": 2023, "make": "Honda", "model": "CR-V", "trim": "EX",
         "body_type": "SUV", "drivetrain": "AWD", "fuel_type": "Gasoline", "mileage": m,
         "list_price": 28499.0, "warranty_tier": "Certified", "status": "available",
         "days_in_stock": 5, "exterior_color": "Red"}
        for s, m in (("AC-1011", 30252), ("AC-1013", 34561))]


def fake_chat(monkeypatch, *replies):
    from types import SimpleNamespace

    from langchain_core.messages import AIMessage

    from automind.agents import graph

    left, prompts = list(replies), []

    def invoke(msgs):
        prompts.append(msgs)
        return AIMessage([{"type": "text", "text": left.pop(0)}])   # blocks, as Claude returns

    monkeypatch.setattr(graph, "chat", lambda role: SimpleNamespace(invoke=invoke))
    return prompts


def test_inventory_answer_never_drops_a_matching_vehicle(monkeypatch):
    from automind.agents.graph import inventory_answer

    question, partial = "Hondas under 35,000 miles", "There is one: [Inventory: AC-1011]"
    full = "Two: [Inventory: AC-1011] and [Inventory: AC-1013]"

    prompts = fake_chat(monkeypatch, full)
    assert inventory_answer(question, {}, ROWS, []) == full and len(prompts) == 1

    prompts = fake_chat(monkeypatch, partial, full)
    assert inventory_answer(question, {}, ROWS, []) == full
    assert "AC-1013" in prompts[1][-1][1]

    fake_chat(monkeypatch, partial, partial)
    listed = inventory_answer(question, {}, ROWS, [])
    assert "There is one" not in listed and "AC-1011" in listed and "34,561 miles" in listed


def graph_partial(question):
    from automind.agents.graph import PARTIAL_RX

    return PARTIAL_RX.search(question)


def test_count_and_cheapest_questions_may_name_fewer_vehicles(monkeypatch):
    from automind.agents.graph import inventory_answer

    assert not graph_partial("Hondas for at most $30,000")
    for question in ("What is the cheapest Honda?", "How many Hondas do you have?"):
        prompts = fake_chat(monkeypatch, "[Inventory: AC-1011]")
        assert inventory_answer(question, {}, ROWS, []) == "[Inventory: AC-1011]"
        assert len(prompts) == 1


def test_tier_questions_get_the_rule_and_the_cars(monkeypatch):
    from automind.agents import graph
    from automind.retrieval.hybrid import Hit, cite_tag
    from automind.sql.inventory import InventoryFilter

    hit = Hit(1, "warranty_policy", "Warranty Policy", "warranty", "P > 1. Warranty tiers", "",
              "As-Is: no dealership warranty.")
    monkeypatch.setattr(graph, "find_section", lambda *a, **k: [hit])
    assert graph.tier_policy(InventoryFilter(warranty_tiers=["As-Is"])) == [hit]
    for f in (InventoryFilter(), InventoryFilter(warranty_tiers=["As-Is"], max_price=12000),
              InventoryFilter(warranty_tiers=["As-Is"], statuses=["sold"])):
        assert graph.tier_policy(f) == []

    monkeypatch.setattr(graph, "_inventory_filter",
                        lambda q: InventoryFilter(warranty_tiers=["As-Is"]))
    monkeypatch.setattr(graph.inv, "search_inventory", lambda f: ROWS)
    cars_only = "[Inventory: AC-1011] [Inventory: AC-1013]"
    fake_chat(monkeypatch, cars_only, cars_only)
    out = graph.sql({"question": "Which vehicles are sold as-is?"})
    assert "no dealership warranty" in out["answer"] and cite_tag(hit) in out["answer"]
    assert out["context_sources"] == ["warranty_policy"] and cite_tag(hit) in out["citations"]
