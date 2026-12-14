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
                    # LangChain's input_tokens already includes cached tokens (both providers)
                    d = usage.get("input_token_details") or {}
                    write = (d.get("cache_creation") or 0) + (d.get("ephemeral_5m_input_tokens")
                                                              or 0) + (
                        d.get("ephemeral_1h_input_tokens") or 0)
                    record_llm(model, usage.get("input_tokens", 0), usage.get("output_tokens", 0),
                               cache_read=d.get("cache_read") or 0, cache_write=write)
