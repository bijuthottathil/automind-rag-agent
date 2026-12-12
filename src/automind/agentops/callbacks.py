"""LangChain callback that feeds every chat-model call's token usage into the tracer."""
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from automind.agentops.tracer import record_llm


class UsageCallback(BaseCallbackHandler):
    def __init__(self, model: str) -> None:
        self.model = model

    def on_llm_end(self, response: LLMResult, **_: Any) -> None:
        for gens in response.generations:
            for g in gens:
                msg = getattr(g, "message", None)
                usage = getattr(msg, "usage_metadata", None) or {}
                if usage:
                    model = (getattr(msg, "response_metadata", {}) or {}).get("model_name",
                                                                              self.model)
                    record_llm(model, usage.get("input_tokens", 0), usage.get("output_tokens", 0))
