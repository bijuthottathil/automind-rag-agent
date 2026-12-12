import json
from functools import lru_cache

from langchain_core.language_models.chat_models import BaseChatModel

from automind.agentops.callbacks import UsageCallback
from automind.config import get_settings, model_for


@lru_cache
def chat(role: str = "generation") -> BaseChatModel:
    """Chat model per role.

    Claude (default): sampling parameters stay at their defaults (current Claude models reject
    non-default temperature); effort controls depth and cost instead.
    Ollama (LLM_PROVIDER=ollama): a local open model, temperature 0 and a context window large
    enough for the packed sources. Free; tokens are still traced, cost is recorded as $0.
    """
    s, model = get_settings(), model_for(role)
    if s.llm_provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=model, base_url=s.ollama_base_url, temperature=0,
                          num_ctx=s.ollama_num_ctx, num_predict=2048,
                          callbacks=[UsageCallback(model)])
    from langchain_anthropic import ChatAnthropic

    effort = {"generation": s.generation_effort, "router": s.router_effort,
              "judge": "medium"}[role]
    return ChatAnthropic(model=model, max_tokens=4096, output_config={"effort": effort},
                         api_key=s.anthropic_api_key or None, callbacks=[UsageCallback(model)])


def structured(role: str, schema):
    """Structured output, validated into the pydantic schema.

    Claude: native JSON-schema mode (output_config.format), no forced tool call.
    Ollama: JSON mode with the schema in the system prompt. Ollama's schema-constrained
    decoding forces keys into the schema's order, so a small model that skips a key it meant
    to write later can't go back: "Certified SUVs under 30,000 miles" lost the mileage because
    max_mileage comes before warranty_tiers in the schema. Plain JSON mode lets it write keys
    in its own order; pydantic still rejects anything off-schema.
    """
    if get_settings().llm_provider != "ollama":
        return chat(role).with_structured_output(schema, method="json_schema")
    from langchain_core.runnables import RunnableLambda
    from pydantic import ValidationError

    hint = ("Reply with one JSON object that matches this JSON schema (keys in any order, omit "
            f"fields that do not apply):\n{json.dumps(schema.model_json_schema())}")

    def add_schema(messages: list) -> list:
        msgs = list(messages)
        if msgs and isinstance(msgs[0], tuple) and msgs[0][0] == "system":
            return [("system", f"{msgs[0][1]}\n\n{hint}"), *msgs[1:]]
        return [("system", hint), *msgs]

    def parse(msg):
        try:
            data = json.loads(msg.content)
        except json.JSONDecodeError as e:
            raise StructuredOutputError(str(e), {}) from e
        try:
            return schema.model_validate(data)
        except ValidationError as e:
            raise StructuredOutputError(str(e), data, e) from e

    return (RunnableLambda(add_schema) | chat(role).bind(format="json")
            | RunnableLambda(parse))


class StructuredOutputError(ValueError):
    """The model's JSON did not fit the schema. Carries the raw object so callers can salvage
    the valid part (see agents.graph._inventory_filter)."""

    def __init__(self, message: str, data: dict, error=None) -> None:
        super().__init__(message)
        self.data, self.error = data, error


def salvage(schema, exc: Exception):
    """Validate the model's output without the fields that failed. Returns (object, dropped)."""
    data, err = getattr(exc, "data", None), getattr(exc, "error", None)
    if not isinstance(data, dict) or err is None:
        raise exc
    bad = {str(e["loc"][0]) for e in err.errors() if e.get("loc")}
    return schema.model_validate({k: v for k, v in data.items() if k not in bad}), sorted(bad)
