import asyncio
import logging
from functools import lru_cache

from app.config import get_settings

logger = logging.getLogger(__name__)

_MODEL_NAME = "BAAI/bge-reranker-v2-m3"


@lru_cache(maxsize=1)
def _get_reranker():
    try:
        from sentence_transformers import CrossEncoder

        model = CrossEncoder(_MODEL_NAME)
        return model
    except ImportError:
        logger.error("sentence-transformers not installed. Reranking disabled.")
        return None


async def rerank(
    query: str,
    passages: list[dict],
    top_k: int = 5,
) -> list[dict]:
    if not passages:
        return []

    if not get_settings().enable_reranker:
        return passages[:top_k]

    model = _get_reranker()
    if not model:
        return passages[:top_k]

    pairs = [(query, p["text"]) for p in passages]
    scores = await asyncio.to_thread(model.predict, pairs)

    for passage, score in zip(passages, scores):
        passage["rerank_score"] = float(score)

    ranked = sorted(passages, key=lambda x: x["rerank_score"], reverse=True)
    return ranked[:top_k]
