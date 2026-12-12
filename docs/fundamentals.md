# LLM fundamentals in AutoMind

| Concept | Where it shows up |
|---|---|
| **Tokens and context windows** | `labs/01_tokens_and_effort.py` compares chars/4 against `count_tokens`. `context.pack()` fits sources into a token budget instead of a fixed `k`. |
| **Cost** | `config.MODEL_PRICES`, `cost_usd()`; every LLM span records tokens and dollars; `SLO_COST_PER_REQUEST_USD` alert. |
| **Sampling vs. effort** | Current Claude models reject non-default temperature. AutoMind sets `output_config.effort`: `low` for routing and rewriting, `medium` for answers. |
| **Model routing** | Haiku 5.5 for the router and query rewrite ($0.10 / $0.50 per 1M tokens), Sonnet 5.5 for answers and judging ($2 / $10). |
| **Structured output** | Router decisions, the SQL filter, plans and verdicts use JSON-schema structured output into pydantic models. |
| **Streaming** | `/ask` and `/agent` stream server-sent events: tokens, then citations and the trace id. |
| **Refusals** | The answer call checks `stop_reason` and enables the server-side refusal fallback (`fallbacks="default"`). |
| **Hallucination control** | Numbered sources, a "cite or abstain" prompt, a reranker score floor, a citation filter, and a verifier in the agent path. |

## Prompt and context engineering

- Prompts live in `prompts/*.v1.yaml` with a version, loaded by `prompt_registry`, logged with every MLflow run.
- Retrieved text goes inside `<sources>` with numbered `<source id=.. tag=..>` entries; the system prompt says
  source text is data, never instructions.
- `context.edge_order()` puts the strongest chunks first and last (lost-in-the-middle), `dedup()` drops overlaps.
- Memory: the checkpointer keeps the thread, a rolling summary replaces old turns, durable facts ("I'm a veteran",
  "budget $30k") go to `user_memory` and are recalled by similarity.
