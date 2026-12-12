from functools import lru_cache

import numpy as np

from automind.config import get_settings


@lru_cache
def _model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(get_settings().embedding_model)


def embed_texts(texts: list[str]) -> list[np.ndarray]:
    return list(_model().encode(texts, normalize_embeddings=True, batch_size=32))


def embed_query(text: str) -> np.ndarray:
    # bge models expect this instruction prefix on queries
    return embed_texts([f"Represent this sentence for searching relevant passages: {text}"])[0]
