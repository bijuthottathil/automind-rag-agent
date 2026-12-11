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
    """Structured output via native JSON schema mode (Claude: output_config.format, no forced
    tool call; Ollama: the `format` parameter)."""
    return chat(role).with_structured_output(schema, method="json_schema")
