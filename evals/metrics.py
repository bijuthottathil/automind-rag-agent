"""Evaluation metrics.

Deterministic (no LLM, cheap enough for every PR):
  context_precision   rank-weighted precision of retrieved chunks (Ragas-style average precision);
                      a chunk is relevant when it comes from an expected source document
  context_recall      share of the expected evidence quotes present in the retrieved chunks
  hit_rate_at_k       at least one expected quote retrieved
  mrr                 1 / rank of the first chunk containing an expected quote
  citation_accuracy   share of the answer's citations that point at an expected citation
  sql_f1              F1 between returned and expected stock numbers
  abstention_correct  abstained exactly when it should
LLM-judged (Claude as judge, evals/judge.py): faithfulness, answer_relevancy, answer_correctness.
Operational: latency percentiles, retrieval latency, tokens, cost, error rate (from AgentOps runs).
"""
import re


def norm(s: str) -> str:
    for a, b in [("’", "'"), ("–", "-"), ("**", "")]:
        s = s.replace(a, b)
    return re.sub(r"\s+", "", s.lower())


def quote_found(quote: str, contexts: list[str]) -> int | None:
    """1-based rank of the first context containing the quote, else None."""
    q = norm(quote)
    for i, c in enumerate(contexts, start=1):
        if q in norm(c):
            return i
    return None


def context_precision(retrieved_sources: list[str], expected_sources: list[str]) -> float | None:
    """Average precision over the ranked list: sum(P@i * rel_i) / relevant retrieved."""
    if not expected_sources or not retrieved_sources:
        return None if not expected_sources else 0.0
    rel = [s in expected_sources for s in retrieved_sources]
    hits, total = 0, 0.0
    for i, r in enumerate(rel, start=1):
        if r:
            hits += 1
            total += hits / i
    return total / hits if hits else 0.0


def context_recall(expected_quotes: list[str], contexts: list[str]) -> float | None:
    if not expected_quotes:
        return None
    return sum(quote_found(q, contexts) is not None for q in expected_quotes) / len(expected_quotes)


def hit_rate(expected_quotes: list[str], contexts: list[str], k: int) -> float | None:
    if not expected_quotes:
        return None
    return float(any(quote_found(q, contexts[:k]) is not None for q in expected_quotes))


def reciprocal_rank(expected_quotes: list[str], contexts: list[str]) -> float | None:
    if not expected_quotes:
        return None
    ranks = [r for q in expected_quotes if (r := quote_found(q, contexts)) is not None]
    return 1.0 / min(ranks) if ranks else 0.0


def citation_accuracy(cited: list[str], expected: list[str]) -> float | None:
    """Share of citations that support the answer (match an expected citation)."""
    if not cited:
        return None
    exp = {norm(e) for e in expected}
    return sum(norm(c) in exp for c in cited) / len(cited)


def sql_f1(returned: list[str], expected: list[str]) -> float:
    r, e = set(returned), set(expected)
    if not r and not e:
        return 1.0
    if not r or not e:
        return 0.0
    tp = len(r & e)
    if tp == 0:
        return 0.0
    p, rc = tp / len(r), tp / len(e)
    return 2 * p * rc / (p + rc)


def abstention_correct(answer_text: str, should_abstain: bool) -> float:
    t = answer_text.strip()
    abstained = t.startswith("Not covered by the sources") or t.startswith("No vehicles in stock")
    return float(abstained == should_abstain)


def facts_found(answer: str, facts: dict) -> float | None:
    """Share of expected numbers (prices, payments, counts) that appear in the answer."""
    nums = [v for v in facts.values() if isinstance(v, int | float) and not isinstance(v, bool)]
    if not nums:
        return None
    text = answer.replace(",", "")
    return sum(any(f in text for f in {f"{v:g}", f"{v:.1f}", f"{v:.2f}"}) for v in nums) / len(nums)


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def p95(values: list[float]) -> float:
    return percentile(values, 0.95)
