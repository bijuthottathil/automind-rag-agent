from typing import Annotated, Literal, TypedDict

from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


def merge_findings(old: list | None, new: list | None) -> list:
    """Parallel researchers append; an explicit empty list resets at the start of a turn."""
    if new == []:
        return []
    return (old or []) + (new or [])


class Finding(TypedDict):
    task: str
    notes: str
    tools_used: list[str]


class AgentState(TypedDict, total=False):
    messages: Annotated[list, add_messages]   # short-term memory (checkpointed per thread)
    user_id: str
    question: str
    memories: list[str]                       # long-term memory recalled for this user
    summary: str                              # rolling summary of older turns
    route: str
    tasks: list[str]
    findings: Annotated[list[Finding], merge_findings]   # fan-in from parallel researchers
    draft: str
    feedback: str
    attempts: int
    answer: str


class Route(BaseModel):
    route: Literal["rag", "agentic", "out_of_scope"]
    reason: str = Field(description="One sentence")


class Plan(BaseModel):
    tasks: list[str] = Field(min_length=1, max_length=4)


class Verdict(BaseModel):
    passed: bool
    issues: list[str] = Field(default_factory=list)
