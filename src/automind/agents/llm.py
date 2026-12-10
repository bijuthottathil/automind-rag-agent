from functools import lru_cache

from langchain_anthropic import ChatAnthropic

from automind.agentops.callbacks import UsageCallback
from automind.config import get_settings


@lru_cache
def chat(role: str = "generation") -> ChatAnthropic:
    """Chat model per role. Sampling parameters are left at their defaults (current Claude
    models reject non-default temperature); effort controls depth and cost instead."""
    s = get_settings()
    model, effort = {"generation": (s.generation_model, s.generation_effort),
                     "router": (s.router_model, s.router_effort),
                     "judge": (s.judge_model, "medium")}[role]
    return ChatAnthropic(model=model, max_tokens=4096, output_config={"effort": effort},
                         api_key=s.anthropic_api_key or None, callbacks=[UsageCallback(model)])


def structured(role: str, schema):
    """Structured output via the API's native JSON schema mode (no forced tool call)."""
    return chat(role).with_structured_output(schema, method="json_schema")
