"""ReAct researcher: reason -> call a tool -> observe -> repeat, as a LangGraph loop.

Agentic RAG + SQL: the agent decides whether to search documents, query inventory, pull review
statistics or run a calculator, grades what came back, and re-queries until it has evidence.
"""
from functools import lru_cache

import psycopg
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from automind.agents.llm import chat
from automind.agents.state import Finding
from automind.prompt_registry import system
from automind.tools.langchain_tools import RESEARCH_TOOLS

MAX_STEPS = 12  # recursion limit: bounds cost and stops tool loops


def tool_error(e: Exception) -> str:
    """The model can fix its own bad arguments. It cannot fix a missing column or a permission, so
    those stop the run with the real error instead of retrying until MAX_STEPS."""
    if isinstance(e, psycopg.ProgrammingError):
        raise e
    return f"Error: {e!r}\nPlease fix your mistakes."


@lru_cache
def researcher_graph():
    model = chat("generation").bind_tools(RESEARCH_TOOLS)

    def agent(state: MessagesState):
        return {"messages": [model.invoke(state["messages"])]}

    g = StateGraph(MessagesState)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(RESEARCH_TOOLS, handle_tool_errors=tool_error))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)   # tool call -> tools, else END
    g.add_edge("tools", "agent")
    return g.compile()


def research(task: str, context: str = "") -> Finding:
    msgs = [SystemMessage(system("researcher")),
            HumanMessage(f"{context}\n\nTask: {task}".strip())]
    out = researcher_graph().invoke({"messages": msgs}, {"recursion_limit": MAX_STEPS})
    tools_used = [tc["name"] for m in out["messages"] if isinstance(m, AIMessage)
                  for tc in (m.tool_calls or [])]
    evidence = "\n\n".join(m.content for m in out["messages"]
                           if m.type == "tool" and isinstance(m.content, str))
    passages = [tuple(p) for m in out["messages"] if m.type == "tool" for p in (m.artifact or [])]
    final = out["messages"][-1].content
    notes = final if isinstance(final, str) else "".join(
        b.get("text", "") for b in final if isinstance(b, dict))
    return Finding(task=task, notes=f"{notes}\n\n<evidence>\n{evidence}\n</evidence>",
                   tools_used=tools_used, passages=passages)
