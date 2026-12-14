import json
from functools import lru_cache

from langchain_core.language_models.chat_models import BaseChatModel

from automind.agentops.callbacks import UsageCallback
from automind.config import get_settings, model_for, provider_for


@lru_cache
def chat(role: str = "generation") -> BaseChatModel:
    """Chat model per role.

    Claude (default): sampling parameters stay at their defaults (current Claude models reject
    non-default temperature); effort controls depth and cost instead.
    OpenAI / Databricks (LLM_PROVIDER=openai | databricks): OpenAI-compatible chat API,
    temperature 0; Databricks signs in through a CLI profile (DATABRICKS_PROFILE).
    Ollama (LLM_PROVIDER=ollama): a local open model, temperature 0 and a context window large
    enough for the packed sources. Free; tokens are still traced, cost is recorded as $0.
    """
    s, model, provider = get_settings(), model_for(role), provider_for(role)
    own = role == "eval" and bool(s.eval_provider)   # eval judge with its own endpoint and key
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=model, base_url=(s.eval_base_url if own else "")
                          or s.ollama_base_url, temperature=0,
                          num_ctx=s.ollama_num_ctx, num_predict=2048,
                          callbacks=[UsageCallback(model)])
    if provider == "databricks":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, temperature=0, max_tokens=4096,
                          **databricks_profile_client(s.databricks_profile),
                          stream_usage=True, callbacks=[UsageCallback(model)])
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, temperature=0, max_tokens=4096,
                          # The eval judge falls back to the app's key and URL when it has none
                          api_key=(s.eval_api_key if own else "") or s.openai_api_key or None,
                          base_url=(s.eval_base_url if own else "") or s.openai_base_url or None,
                          stream_usage=True, callbacks=[UsageCallback(model)])
    effort = {"generation": s.generation_effort, "router": s.router_effort,
              "judge": "medium"}.get(role, "medium")
    cls = caching_chat_anthropic() if s.prompt_cache else _chat_anthropic()
    return cls(model=model, max_tokens=4096, output_config={"effort": effort},
                         api_key=(s.eval_api_key if own else "") or s.anthropic_api_key or None,
                         callbacks=[UsageCallback(model)])


def _chat_anthropic():
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic


def add_cache_control(payload: dict) -> dict:
    """Prompt caching for a Messages API payload.

    1. A breakpoint on the last system block: tools and system render first, so every request
       of a role (router, researcher, analyst) shares that prefix across all users.
    2. In a tool loop (the payload carries tool results), top-level automatic caching as well:
       each step of a ReAct researcher resends the whole conversation, and automatic caching
       moves the breakpoint forward so the next step reads everything before it from cache.
       One-shot calls do not get it: their tail is unique, so a write there is never read back.
    Prefixes under the model's minimum (512 tokens on current models) are silently not cached.
    """
    system = payload.get("system")
    if isinstance(system, str) and system:
        payload["system"] = [{"type": "text", "text": system,
                              "cache_control": {"type": "ephemeral"}}]
    elif isinstance(system, list) and system and isinstance(system[-1], dict):
        system[-1].setdefault("cache_control", {"type": "ephemeral"})
    in_tool_loop = any(isinstance(m.get("content"), list) and any(
        isinstance(b, dict) and b.get("type") == "tool_result" for b in m["content"])
        for m in payload.get("messages", []))
    if in_tool_loop:
        payload.setdefault("cache_control", {"type": "ephemeral"})
    return payload


@lru_cache
def caching_chat_anthropic():
    ChatAnthropic = _chat_anthropic()  # noqa: N806

    class CachingChatAnthropic(ChatAnthropic):
        def _get_request_payload(self, *args, **kwargs) -> dict:
            return add_cache_control(super()._get_request_payload(*args, **kwargs))

    return CachingChatAnthropic


class DatabricksAuth:
    """httpx auth hook: a fresh Authorization header from the Databricks SDK on every request,
    so a CLI (OAuth) login that expires hourly keeps working through a long eval run."""

    def __init__(self, config) -> None:
        self.config = config

    def __call__(self, request):
        request.headers.update(self.config.authenticate())
        return request


def databricks_profile_client(profile: str, base_url: str = "") -> dict:
    """ChatOpenAI arguments for Databricks serving endpoints, signed in via a CLI profile."""
    import httpx
    from databricks.sdk.core import Config

    cfg = Config(profile=profile or None)
    return {"api_key": "databricks-profile",   # placeholder: DatabricksAuth sets the real header
            "base_url": base_url or f"{cfg.host.rstrip('/')}/serving-endpoints",
            "http_client": httpx.Client(auth=DatabricksAuth(cfg), timeout=120)}


def structured(role: str, schema):
    """Structured output, validated into the pydantic schema.

    Claude: native JSON-schema mode (output_config.format), no forced tool call.
    OpenAI and Databricks: the same JSON-mode path as Ollama (response_format json_object), so
    it also works against OpenAI-compatible APIs that lack strict schema support.
    Ollama: JSON mode with the schema in the system prompt. Ollama's schema-constrained
    decoding forces keys into the schema's order, so a small model that skips a key it meant
    to write later can't go back: "Certified SUVs under 30,000 miles" lost the mileage because
    max_mileage comes before warranty_tiers in the schema. Plain JSON mode lets it write keys
    in its own order; pydantic still rejects anything off-schema.
    """
    provider = provider_for(role)
    if provider == "anthropic":
        return chat(role).with_structured_output(schema, method="json_schema")
    from langchain_core.runnables import RunnableLambda
    from pydantic import ValidationError

    hint = ("Reply with one JSON object that matches this JSON schema (keys in any order, omit "
            f"fields that do not apply):\n{json.dumps(schema.model_json_schema())}")

    def add_schema(messages: list) -> list:
        msgs = list(messages)
        if provider != "ollama" and msgs and isinstance(msgs[-1], tuple) and msgs[-1][0] == "user":
            # Some OpenAI-compatible servers (Databricks) reject json_object mode unless the
            # user message itself contains the lowercase word "json".
            msgs[-1] = ("user", f"{msgs[-1][1]}\n\nReply in json.")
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

    json_mode = ({"response_format": {"type": "json_object"}} if provider != "ollama"
                 else {"format": "json"})
    return (RunnableLambda(add_schema) | chat(role).bind(**json_mode)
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
