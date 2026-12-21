"""LLM-as-judge for generation metrics: faithfulness, answer relevancy, answer correctness.
Runs on the "eval" role: EVAL_PROVIDER / EVAL_MODEL if set, else the app's judge model."""
from pydantic import BaseModel, Field

from automind.agents.llm import structured
from automind.prompt_registry import system

JUDGE_PROMPT = "v2"   # v2: reason before scoring


class Scores(BaseModel):
    # Field order is generation order: the reasoning comes first, so the scores follow it.
    reason: str = Field(description="Check the claims and compare with the reference first")
    faithfulness: float = Field(ge=0, le=1)
    answer_relevancy: float = Field(ge=0, le=1)
    answer_correctness: float = Field(ge=0, le=1, description="Agreement with the reference answer")


def judge(question: str, answer: str, contexts: list[str], reference: str) -> Scores:
    ctx = "\n\n".join(f"<context>{c}</context>" for c in contexts[:10]) or "(none)"
    return structured("eval", Scores).invoke([
        ("system", system("judge", JUDGE_PROMPT)),
        ("user", f"Question: {question}\n\nRetrieved context:\n{ctx}\n\n"
                 f"Reference answer: {reference}\n\nAnswer to grade:\n{answer}")])
