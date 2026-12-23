from functools import lru_cache

from automind.config import get_settings
from automind.retrieval.hybrid import Hit


@lru_cache
def _model():
    from sentence_transformers import CrossEncoder
    s = get_settings()
    return CrossEncoder(s.reranker_model, max_length=s.reranker_max_length)


def rerank(query: str, hits: list[Hit], top_n: int) -> list[Hit]:
    if not hits:
        return []
    from torch.nn import Sigmoid
    # Relevance 0..1 for the abstain gate. The activation is explicit: activation_fn=None means the
    # model's default, which is already a sigmoid, and a second one lifted nonsense to 0.50.
    scores = _model().predict([(query, f"{h.title} > {h.section_path}\n{h.text}") for h in hits],
                              activation_fn=Sigmoid())
    for h, sc in zip(hits, scores, strict=True):
        h.score = float(sc)
    return sorted(hits, key=lambda h: h.score, reverse=True)[:top_n]
