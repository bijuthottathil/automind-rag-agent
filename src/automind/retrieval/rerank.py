import math
from functools import lru_cache

from automind.config import get_settings
from automind.retrieval.hybrid import Hit


@lru_cache
def _model():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(get_settings().reranker_model)


def rerank(query: str, hits: list[Hit], top_n: int) -> list[Hit]:
    if not hits:
        return []
    scores = _model().predict([(query, f"{h.title} > {h.section_path}\n{h.text}") for h in hits],
                              activation_fn=None)
    for h, sc in zip(hits, scores, strict=True):
        h.score = 1 / (1 + math.exp(-float(sc)))  # sigmoid to 0..1 for the abstain gate
    return sorted(hits, key=lambda h: h.score, reverse=True)[:top_n]
