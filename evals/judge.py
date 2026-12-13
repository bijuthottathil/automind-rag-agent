"""LLM-as-judge for generation metrics: faithfulness, answer relevancy, answer correctness.
Runs on the "eval" role: EVAL_PROVIDER / EVAL_MODEL if set, else the app's judge model."""
from pydantic import BaseModel, Field

from automind.agents.llm import structured
from automind.prompt_registry import system


class Scores(BaseModel):
    faithfulness: float = Field(ge=0, le=1)
    answer_relevancy: float = Field(ge=0, le=1)
    answer_correctness: float = Field(ge=0, le=1, description="Agreement with the reference answer")
    reason: str


def judge(question: str, answer: str, contexts: list[str], reference: str) -> Scores:
    ctx = "\n\n".join(f"<context>{c}</context>" for c in contexts[:10]) or "(none)"
    return structured("eval", Scores).invoke([
        ("system", system("judge") + "\n- answer_correctness: agreement with the reference answer "
                                     "on the facts that matter (numbers, coverage, yes/no)."),
        ("user", f"Question: {question}\n\nRetrieved context:\n{ctx}\n\n"
                 f"Reference answer: {reference}\n\nAnswer to grade:\n{answer}")])
