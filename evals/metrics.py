"""Metrics that need no LLM, so they are cheap enough to run on every PR."""


def hit_at_k(
    retrieved_pages: list[tuple[str, int]], source: str, pages: list[int], k: int
) -> float:
    top = retrieved_pages[:k]
    return float(any(s == source and p in pages for s, p in top))


def reciprocal_rank(retrieved_pages: list[tuple[str, int]], source: str, pages: list[int],
                    k: int = 10) -> float:
    for rank, (s, p) in enumerate(retrieved_pages[:k], start=1):
        if s == source and p in pages:
            return 1.0 / rank
    return 0.0


def abstention_correct(answer_text: str, should_abstain: bool) -> float:
    abstained = answer_text.strip().startswith("Not covered by the sources")
    return float(abstained == should_abstain)


def p95(values: list[float]) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    return v[min(len(v) - 1, int(round(0.95 * (len(v) - 1))))]
