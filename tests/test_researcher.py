"""The researcher retries the model's mistakes, but not a broken database."""
import psycopg
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from automind.agents.researcher import tool_error


def run_tool(error: Exception):
    @tool
    def broken() -> str:
        """Always fails."""
        raise error

    g = StateGraph(MessagesState)
    g.add_node("tools", ToolNode([broken], handle_tool_errors=tool_error))
    g.add_edge(START, "tools")
    call = AIMessage("", tool_calls=[{"name": "broken", "args": {}, "id": "1"}])
    return g.compile().invoke({"messages": [HumanMessage("q"), call]})["messages"][-1].content


def test_bad_arguments_go_back_to_the_model():
    assert "bad model key" in run_tool(ValueError("bad model key"))


def test_database_fault_stops_the_run():
    with pytest.raises(psycopg.errors.UndefinedColumn):
        run_tool(psycopg.errors.UndefinedColumn("column c.section_id does not exist"))
