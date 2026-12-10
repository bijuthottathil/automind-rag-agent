"""Multi-agent supervisor graph.

load_context -> router -+-> rag (fast path: hybrid RAG + cited answer)
                        +-> out_of_scope
                        +-> planner -> researcher x N (parallel, Send) -> analyst <-> verifier
                                                                          -> finalize
"""
import re

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from regrag.agents import memory
from regrag.agents.llm import chat
from regrag.agents.researcher import research
from regrag.agents.state import AgentState, Plan, Route, Verdict
from regrag.generation.answer import answer as rag_answer
from regrag.generation.guards import looks_like_injection
from regrag.prompt_registry import system
from regrag.retrieval.pipeline import retrieve

MAX_REVISIONS = 2
TAG_RX = re.compile(r"\[[^\[\]]+?, pp?\. [\d\-]+\]")
OUT_OF_SCOPE = ("Not covered by the sources. I can answer questions about pharmaceutical "
                "cold-chain storage, transport and Good Distribution Practice.")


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
    except Exception:
        memories = []
    summary = memory.summarize_if_long(state["messages"], state.get("summary", ""))
    return {"question": question, "memories": memories, "summary": summary,
            "findings": [], "attempts": 0, "feedback": ""}


def router(state: AgentState) -> AgentState:
    if looks_like_injection(state["question"]):
        return {"route": "out_of_scope"}
    r = chat("rewrite").with_structured_output(Route).invoke(
        [("system", system("router")), ("user", f"{_context(state)}\n\n{state['question']}")])
    return {"route": r.route}


def rag(state: AgentState) -> AgentState:
    _, hits = retrieve(state["question"])
    ans = rag_answer(state["question"], hits)
    refs = "\n".join(f"[{c.n}] {c.source}, p. {c.page_start}" for c in ans.citations)
    text = f"{ans.text}\n\n{refs}".strip()
    return {"answer": text, "messages": [AIMessage(text)]}


def out_of_scope(state: AgentState) -> AgentState:
    return {"answer": OUT_OF_SCOPE, "messages": [AIMessage(OUT_OF_SCOPE)]}


def planner(state: AgentState) -> AgentState:
    plan = chat("rewrite").with_structured_output(Plan).invoke(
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
        [("system", system("analyst")),
         ("user", f"Question: {state['question']}\n\nFindings:\n{findings}{fb}")]).content
    return {"draft": draft, "attempts": state.get("attempts", 0) + 1}


def verifier(state: AgentState) -> AgentState:
    evidence = "\n".join(f["notes"] for f in state["findings"])
    # Deterministic check first: every citation tag must exist in the gathered evidence.
    bad = [t for t in set(TAG_RX.findall(state["draft"])) if t not in evidence]
    issues = [f"Citation {t} does not appear in the evidence" for t in bad]
    if not TAG_RX.search(state["draft"]):
        issues.append("The draft has no citations")
    if not issues:
        v = chat("judge").with_structured_output(Verdict).invoke(
            [("system", system("verifier")),
             ("user", f"Evidence:\n{evidence}\n\nDraft:\n{state['draft']}")])
        issues = [] if v.passed else v.issues
    return {"feedback": "\n".join(f"- {i}" for i in issues)}


def after_verify(state: AgentState) -> str:
    if state["feedback"] and state["attempts"] < MAX_REVISIONS:
        return "analyst"
    return "finalize"


def finalize(state: AgentState) -> AgentState:
    text = state["draft"]
    if state.get("feedback"):
        text += ("\n\nNote: an automated check could not verify every statement above "
                 "against the sources. Confirm the cited sections before relying on them.")
    return {"answer": text, "messages": [AIMessage(text)]}


def save_memory(state: AgentState) -> AgentState:
    try:
        memory.remember(state.get("user_id", "anon"), state["question"])
    except Exception:
        pass
    return {}


def build_graph(checkpointer=None):
    g = StateGraph(AgentState)
    for name, fn in [("load_context", load_context), ("router", router), ("rag", rag),
                     ("out_of_scope", out_of_scope), ("planner", planner),
                     ("researcher", researcher), ("analyst", analyst), ("verifier", verifier),
                     ("finalize", finalize), ("save_memory", save_memory)]:
        g.add_node(name, fn)
    g.add_edge(START, "load_context")
    g.add_edge("load_context", "router")
    g.add_conditional_edges("router", lambda s: {"rag": "rag", "agentic": "planner"}
                            .get(s["route"], "out_of_scope"),
                            ["rag", "planner", "out_of_scope"])
    g.add_conditional_edges("planner", fan_out, ["researcher"])
    g.add_edge("researcher", "analyst")
    g.add_edge("analyst", "verifier")
    g.add_conditional_edges("verifier", after_verify, ["analyst", "finalize"])
    g.add_edge("rag", "save_memory")
    g.add_edge("finalize", "save_memory")
    g.add_edge("out_of_scope", END)
    g.add_edge("save_memory", END)
    return g.compile(checkpointer=checkpointer or memory.checkpointer())


def ask(question: str, thread_id: str, user_id: str = "anon", graph=None) -> AgentState:
    graph = graph or build_graph()
    return graph.invoke({"messages": [HumanMessage(question)], "user_id": user_id},
                        {"configurable": {"thread_id": thread_id}})
