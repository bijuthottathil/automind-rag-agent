# LLM fundamentals, as applied in RegRAG

Short notes that tie each concept to a decision in this codebase. Fill in the measured
numbers from `labs/01_tokens_and_sampling.py`.

| Concept | Where it shows up | Decision |
| --- | --- | --- |
| Tokenization | `context.py` budget, cost per query | Budget evidence in tokens, not characters; measure the chars/4 error |
| Transformer attention and position | `context.edge_order` | Strongest evidence at the start and end of the context ("lost in the middle") |
| Context window | `context.pack` | Fixed 6,000-token evidence budget keeps latency and cost predictable |
| Embeddings (encoder models) | `retrieval/embed.py` | Small bi-encoder for recall, cross-encoder reranker for precision |
| Sampling, temperature | `agents/llm.py`, lab 1 | Temperature 0 for grounded answers and judges |
| Decoder-only generation | `generation/answer.py` | Stream tokens to the UI; cite with [n] markers the model copies |
| Structured output | `agents/state.py` (Route, Plan, Verdict) | Schemas instead of parsing free text |
| Hallucination | verifier node, abstain gate | Refuse when evidence is weak; check every citation |

## Measured results
- chars/4 estimate vs counted tokens: _TODO_
- distinct answers at temperature 0.0 vs 1.0: _TODO_
