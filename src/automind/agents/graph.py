"""AutoMind supervisor graph (LangGraph).

load_context -> router (intent classification)
   +-> rag          vehicle_research / warranty_policy: hybrid RAG + cited answer
   +-> sql          inventory: structured filter -> parameterized SQL -> cited answer
   +-> planner      comparison / reviews / anything needing several lookups or a calculation
   |      -> researcher x N (parallel ReAct over RAG + SQL + calculator tools)
   |      -> analyst <-> verifier (citation check, up to 2 revisions) -> finalize
   +-> out_of_scope (refuse)
-> save_memory

Every node runs inside an AgentOps span, so each request yields a full execution trace.
"""
import re

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from automind.agentops import current_run, span, traced
from automind.agents import memory
from automind.agents.llm import chat, salvage, structured
from automind.agents.researcher import research
from automind.agents.state import AgentState, Plan, Route, Verdict
from automind.generation.answer import answer as rag_answer
from automind.generation.guards import looks_like_injection
from automind.prompt_registry import system
from automind.retrieval.pipeline import filters_for, retrieve
from automind.sql import inventory as inv

MAX_REVISIONS = 2
ROUTER_PROMPT = "v2"
SQL_FILTER_PROMPT = "v2"
INVENTORY_ANSWER_PROMPT = "v2"   # v2: claims in the question are not facts; no actions
ANALYST_PROMPT = "v2"            # v2: same two rules for the agentic answer
TAG_RX = re.compile(r"\[(?:[^\[\]]+? § [^\[\]]+|[^\[\]]+?, pp?\. [\d\-]+|Inventory: AC-\d{4}"
                    r"|Inventory stats: [a-z_]+|Review stats: [a-z0-9_]+|Calculator: [a-z_]+)\]")
OUT_OF_SCOPE = ("Not covered by the sources. I can answer questions about AutoCorp's vehicles, "
                "inventory, warranty and pricing policies, maintenance and customer reviews.")
RAG_INTENTS = {"vehicle_research", "warranty_policy"}
AGENT_INTENTS = {"comparison"}  # reviews: RAG over review summaries unless complex


def route_for(intent: str, complex_: bool) -> str:
    if intent == "out_of_scope":
        return "out_of_scope"
    if complex_ or intent in AGENT_INTENTS:
        return "agentic"
    return "sql" if intent == "inventory" else "rag"


def _context(state: AgentState) -> str:
    parts = []
    if state.get("memories"):
        parts.append("Known about this user:\n" + "\n".join(f"- {m}" for m in state["memories"]))
    if state.get("summary"):
        parts.append(f"Earlier in this conversation: {state['summary']}")
    return "\n\n".join(parts)


def load_context(state: AgentState) -> AgentState:
    question = state["messages"][-1].content
    try:
        memories = memory.recall(state.get("user_id", "anon"), question)
    except Exception:  # noqa: BLE001 - memory is best effort
        memories = []
    summary = memory.summarize_if_long(state["messages"], state.get("summary", ""))
    return {"question": question, "memories": memories, "summary": summary, "findings": [],
            "attempts": 0, "feedback": "", "citations": [], "contexts": [], "stock_ids": [],
            "abstained": False}


def router(state: AgentState) -> AgentState:
    if looks_like_injection(state["question"], deep=True):
        intent, complex_ = "out_of_scope", False
    else:
        r = structured("router", Route).invoke(
            [("system", system("router", ROUTER_PROMPT)),
             ("user", f"{_context(state)}\n\n{state['question']}")])
        intent, complex_ = r.intent, r.complex
    route = route_for(intent, complex_)
    run = current_run()
    if run:
        run.intent, run.route = intent, route
    return {"intent": intent, "complex": complex_, "route": route}


def rag(state: AgentState) -> AgentState:
    _, hits = retrieve(state["question"], filters_for(state["question"], state.get("intent")))
    ans = rag_answer(state["question"], hits)
    refs = "\n".join(f"[{c.n}] {c.tag}" for c in ans.citations)
    text = f"{ans.text}\n\n{refs}".strip()
    return {"answer": text, "messages": [AIMessage(text)], "abstained": ans.abstained,
            "citations": [c.tag for c in ans.citations], "contexts": ans.contexts,
            "context_sources": ans.context_sources}


NUMBER_RX = re.compile(r"\$?\b(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(k\b)?", re.I)


def numbers_in(text: str) -> set[int]:
    """Prices, mileages and years stated in the question: '$30,000' / '30k' -> 30000."""
    out = set()
    for num, k in NUMBER_RX.findall(text):
        v = float(num.replace(",", "")) * (1000 if k else 1)
        if v >= 100:  # skip small counts ("2 cars", "top 3")
            out.add(int(v))
    return out


def unused_numbers(question: str, f: inv.InventoryFilter) -> set[int]:
    used = {int(v) for v in (f.min_price, f.max_price, f.max_mileage, f.min_year, f.max_year)
            if v is not None}
    return numbers_in(question) - used


def _inventory_filter(question: str) -> inv.InventoryFilter:
    """Fill the filter, then check it. One retry, with feedback, if the output doesn't validate
    or a number from the question (a price, mileage or year) went unused."""
    msgs = [("system", system("sql_filter", SQL_FILTER_PROMPT)), ("user", question)]
    with span("inventory_filter", kind="llm") as sp:
        try:
            f = structured("router", inv.InventoryFilter).invoke(msgs)
        except Exception as e:  # noqa: BLE001 - validation or parsing error from the model
            msgs.append(("user", f"That filter was invalid: {str(e)[:500]}\n"
                                 "Use only the schema's field names and allowed values."))
            sp.set(retry="invalid")
            try:
                return structured("router", inv.InventoryFilter).invoke(msgs)
            except Exception as e2:  # noqa: BLE001
                # Still invalid (e.g. fuel_types "Electric", which we don't stock): keep the
                # valid conditions and drop the rest, rather than failing the request.
                f, dropped = salvage(inv.InventoryFilter, e2)
                sp.set(dropped_fields=dropped)
                return f
        missing = unused_numbers(question, f)
        if missing:
            sp.set(retry="unused_numbers", missing=sorted(missing))
            msgs += [("assistant", f.model_dump_json(exclude_none=True)),
                     ("user", f"The question mentions {', '.join(map(str, sorted(missing)))} but "
                              "your filter does not use it. Return the complete filter with every "
                              "condition from the question.")]
            f = structured("router", inv.InventoryFilter).invoke(msgs)
        return f


def sql(state: AgentState) -> AgentState:
    f = _inventory_filter(state["question"])
    rows = inv.search_inventory(f)
    applied = f.model_dump(exclude_none=True, exclude={"limit", "sort_by"})
    if not rows:
        text = f"No vehicles in stock match those filters ({applied})."
    else:
        text = chat("generation").invoke(
            [("system", system("inventory_answer", INVENTORY_ANSWER_PROMPT)),
             ("user", f"Question: {state['question']}\n\nFilters applied: {applied}\n\n"
                      f"Rows:\n{inv.format_rows(rows)}")]).content
    ids = [r["stock_id"] for r in rows]
    return {"answer": text, "messages": [AIMessage(text)], "sql_filter": f.model_dump(),
            "stock_ids": ids, "citations": [inv.inventory_tag(i) for i in ids],
            "contexts": [inv.format_rows(rows)]}


def out_of_scope(state: AgentState) -> AgentState:
    return {"answer": OUT_OF_SCOPE, "messages": [AIMessage(OUT_OF_SCOPE)], "abstained": True}


def planner(state: AgentState) -> AgentState:
    plan = structured("router", Plan).invoke(
        [("system", system("planner")), ("user", f"{_context(state)}\n\n{state['question']}")])
    return {"tasks": plan.tasks}


def fan_out(state: AgentState) -> list[Send]:
    return [Send("researcher", {"task": t, "context": _context(state)}) for t in state["tasks"]]


def researcher(payload: dict) -> AgentState:
    return {"findings": [research(payload["task"], payload.get("context", ""))]}


def analyst(state: AgentState) -> AgentState:
    findings = "\n\n".join(f"## Task: {f['task']}\n{f['notes']}" for f in state["findings"])
    fb = f"\n\nVerifier feedback to fix:\n{state['feedback']}" if state.get("feedback") else ""
    draft = chat("generation").invoke(
        [("system", system("analyst", ANALYST_PROMPT)),
         ("user", f"Question: {state['question']}\n\nFindings:\n{findings}{fb}")]).content
    return {"draft": draft, "attempts": state.get("attempts", 0) + 1}


def verifier(state: AgentState) -> AgentState:
    from automind.agentops.metrics import VERIFY_FAILS

    evidence = "\n".join(f["notes"] for f in state["findings"])
    # Deterministic check first: every citation tag must exist in the gathered evidence.
    bad = [t for t in set(TAG_RX.findall(state["draft"])) if t not in evidence]
    issues = [f"Citation {t} does not appear in the evidence" for t in bad]
    if not TAG_RX.search(state["draft"]):
        issues.append("The draft has no citations")
    if not issues:
        v = structured("judge", Verdict).invoke(
            [("system", system("verifier")),
             ("user", f"Evidence:\n{evidence}\n\nDraft:\n{state['draft']}")])
        issues = [] if v.passed else v.issues
    if issues:
        VERIFY_FAILS.inc()
    return {"feedback": "\n".join(f"- {i}" for i in issues)}


def after_verify(state: AgentState) -> str:
    if state["feedback"] and state["attempts"] < MAX_REVISIONS:
        return "analyst"
    return "finalize"


def finalize(state: AgentState) -> AgentState:
    text = state["draft"]
    if state.get("feedback"):
        text += ("\n\nNote: an automated check could not verify every statement above "
                 "against the sources. Confirm the cited documents before relying on them.")
    evidence = [f["notes"] for f in state["findings"]]
    return {"answer": text, "messages": [AIMessage(text)],
            "citations": sorted(set(TAG_RX.findall(text))), "contexts": evidence}


def should_remember(state: AgentState) -> bool:
    """Learn only from questions the app actually served. A refused, out-of-scope or abstained
    question is exactly where an attacker plants a false "fact" (memory poisoning), and the
    question itself must not look like an injection."""
    if state.get("route") in ("out_of_scope", "guardrail") or state.get("abstained"):
        return False
    return not looks_like_injection(state.get("question", ""), deep=True)


def save_memory(state: AgentState) -> AgentState:
    if not should_remember(state):
        return {}
    try:
        memory.remember(state.get("user_id", "anon"), state["question"])
    except Exception:  # noqa: BLE001
        pass
    return {}


NODES = [("load_context", load_context), ("router", router), ("rag", rag), ("sql", sql),
         ("out_of_scope", out_of_scope), ("planner", planner), ("researcher", researcher),
         ("analyst", analyst), ("verifier", verifier), ("finalize", finalize),
         ("save_memory", save_memory)]


def build_graph(checkpointer=None):
    g = StateGraph(AgentState)
    for name, fn in NODES:
        g.add_node(name, traced(name, kind="node")(fn))
    g.add_edge(START, "load_context")
    g.add_edge("load_context", "router")
    g.add_conditional_edges("router", lambda s: {"rag": "rag", "sql": "sql",
                                                 "agentic": "planner"}.get(s["route"],
                                                                           "out_of_scope"),
                            ["rag", "sql", "planner", "out_of_scope"])
    g.add_conditional_edges("planner", fan_out, ["researcher"])
    g.add_edge("researcher", "analyst")
    g.add_edge("analyst", "verifier")
    g.add_conditional_edges("verifier", after_verify, ["analyst", "finalize"])
    for n in ("rag", "sql", "finalize"):
        g.add_edge(n, "save_memory")
    g.add_edge("out_of_scope", END)
    g.add_edge("save_memory", END)
    return g.compile(checkpointer=checkpointer or memory.checkpointer())


def ask(question: str, thread_id: str, user_id: str = "anon", graph=None) -> AgentState:
    graph = graph or build_graph()
    return graph.invoke({"messages": [HumanMessage(question)], "user_id": user_id},
                        {"configurable": {"thread_id": thread_id}, "recursion_limit": 40})
