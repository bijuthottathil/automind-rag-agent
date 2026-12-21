from typing import Annotated, Literal, TypedDict

from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

Intent = Literal["vehicle_research", "warranty_policy", "inventory", "comparison", "reviews",
                 "out_of_scope"]


def merge_findings(old: list | None, new: list | None) -> list:
    """Parallel researchers append; an explicit empty list resets at the start of a turn."""
    if new == []:
        return []
    return (old or []) + (new or [])


class Finding(TypedDict):
    task: str
    notes: str
    tools_used: list[str]
    passages: list[tuple[int, str]]           # (chunk id, source) retrieved, in order


class AgentState(TypedDict, total=False):
    messages: Annotated[list, add_messages]   # short-term memory (checkpointed per thread)
    user_id: str
    question: str
    memories: list[str]                       # long-term memory recalled for this user
    summary: str                              # rolling summary of older turns
    intent: str
    complex: bool
    route: str                                # rag | sql | agentic | out_of_scope
    tasks: list[str]
    findings: Annotated[list[Finding], merge_findings]   # fan-in from parallel researchers
    draft: str
    feedback: str
    attempts: int
    answer: str
    citations: list[str]                      # citation tags shown with the answer
    contexts: list[str]                       # retrieved text, for evals
    context_sources: list[str]                # source id of each retrieved passage
    sql_filter: dict
    stock_ids: list[str]                      # vehicles returned by the SQL path
    abstained: bool


class Route(BaseModel):
    intent: Intent
    complex: bool = Field(description="Needs several lookups or a calculation")
    reason: str = Field(description="One sentence")


class Plan(BaseModel):
    tasks: list[str] = Field(min_length=1, max_length=4)


class Verdict(BaseModel):
    passed: bool
    issues: list[str] = Field(default_factory=list)


class Facts(BaseModel):
    facts: list[str]
