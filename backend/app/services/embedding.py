import logging

import httpx

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


async def embed_texts(
    texts: list[str],
    task: str = "retrieval.passage",
) -> list[list[float]]:
    if not texts:
        return []

    settings = get_settings()
    all_embeddings: list[list[float]] = []

    for i in range(0, len(texts), settings.jina_batch_size):
        batch = texts[i : i + settings.jina_batch_size]
        embeddings = await _call_jina_api(batch, task, settings)
        all_embeddings.extend(embeddings)

    return all_embeddings


async def embed_query(query: str) -> list[float]:
    results = await embed_texts([query], task="retrieval.query")
    return results[0]


async def _call_jina_api(
    texts: list[str],
    task: str,
    settings: Settings,
) -> list[list[float]]:
    headers = {
        "Authorization": f"Bearer {settings.jina_api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": settings.jina_model,
        "input": texts,
        "task": task,
        "dimensions": settings.jina_dimensions,
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        embeddings_url = f"{settings.jina_base_url}/embeddings"
        response = await client.post(embeddings_url, json=payload, headers=headers)
        response.raise_for_status()
        data = response.json()

    embeddings_data = sorted(data["data"], key=lambda x: x["index"])
    return [item["embedding"] for item in embeddings_data]
