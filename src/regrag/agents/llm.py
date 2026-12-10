from functools import lru_cache

from langchain_anthropic import ChatAnthropic

from regrag.config import get_settings


@lru_cache
def chat(role: str = "generation", temperature: float = 0.0) -> ChatAnthropic:
    s = get_settings()
    model = {"generation": s.generation_model, "rewrite": s.rewrite_model,
             "judge": s.judge_model}[role]
    return ChatAnthropic(model=model, temperature=temperature, max_tokens=1500,
                         api_key=s.anthropic_api_key or None)
