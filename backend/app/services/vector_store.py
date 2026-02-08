import logging

from pymilvus import AnnSearchRequest, RRFRanker

from app.config import get_settings
from app.db.milvus import get_milvus_client

logger = logging.getLogger(__name__)


async def insert_chunks(
    document_id: str,
    texts: list[str],
    dense_vectors: list[list[float]],
    chunk_types: list[str],
) -> list[int]:
    settings = get_settings()
    client = get_milvus_client()

    data = []
    for i, (text, vector, chunk_type) in enumerate(
        zip(texts, dense_vectors, chunk_types)
    ):
        data.append(
            {
                "document_id": document_id,
                "chunk_index": i,
                "chunk_type": chunk_type,
                "text": text,
                "dense_vector": vector,
            }
        )

    result = client.insert(
        collection_name=settings.milvus_collection,
        data=data,
    )

    ids = (
        result.get("ids", []) if isinstance(result, dict) else list(result.primary_keys)
    )
    logger.info("Inserted %d chunks for document %s into Milvus", len(ids), document_id)
    return ids


async def hybrid_search(
    query_vector: list[float],
    query_text: str,
    top_k: int = 20,
    document_id: str | None = None,
) -> list[dict]:
    settings = get_settings()
    client = get_milvus_client()

    filter_expr = f'document_id == "{document_id}"' if document_id else ""

    if settings.search_strategy == "dense":
        logger.info("Using Dense Search strategy")
        results = client.search(
            collection_name=settings.milvus_collection,
            data=[query_vector],
            anns_field="dense_vector",
            filter=filter_expr,
            limit=top_k,
            output_fields=["text", "document_id", "chunk_index", "chunk_type"],
            search_params={"metric_type": "COSINE", "params": {"nprobe": 16}},
        )
    else:
        logger.info("Using Hybrid Search strategy (Dense + BM25)")

        dense_params = {
            "data": [query_vector],
            "anns_field": "dense_vector",
            "param": {"metric_type": "COSINE", "params": {"nprobe": 16}},
            "limit": top_k * 2,
        }
        if filter_expr:
            dense_params["expr"] = filter_expr
        req_dense = AnnSearchRequest(**dense_params)

        sparse_params = {
            "data": [query_text],
            "anns_field": "sparse_vector",
            "param": {"metric_type": "BM25"},
            "limit": top_k * 2,
        }
        if filter_expr:
            sparse_params["expr"] = filter_expr
        req_sparse = AnnSearchRequest(**sparse_params)

        results = client.hybrid_search(
            collection_name=settings.milvus_collection,
            reqs=[req_dense, req_sparse],
            ranker=RRFRanker(k=1),
            limit=top_k,
            output_fields=["text", "document_id", "chunk_index", "chunk_type"],
        )

    search_results = []
    for hits in results:
        for hit in hits:
            search_results.append(
                {
                    "id": hit.get("id") if isinstance(hit, dict) else hit.id,
                    "text": hit.get("text", "")
                    if isinstance(hit, dict)
                    else hit.entity.get("text", ""),
                    "score": hit.get("distance", 0.0)
                    if isinstance(hit, dict)
                    else hit.distance,
                    "document_id": hit.get("document_id", "")
                    if isinstance(hit, dict)
                    else hit.entity.get("document_id", ""),
                    "chunk_index": hit.get("chunk_index", 0)
                    if isinstance(hit, dict)
                    else hit.entity.get("chunk_index", 0),
                    "chunk_type": hit.get("chunk_type", "")
                    if isinstance(hit, dict)
                    else hit.entity.get("chunk_type", ""),
                }
            )

    return search_results[:top_k]


async def delete_by_document(document_id: str) -> int:
    settings = get_settings()
    client = get_milvus_client()

    results = client.query(
        collection_name=settings.milvus_collection,
        filter=f'document_id == "{document_id}"',
        output_fields=["id"],
    )
    count = len(results)

    if count > 0:
        client.delete(
            collection_name=settings.milvus_collection,
            filter=f'document_id == "{document_id}"',
        )
        logger.info("Deleted %d vectors for document %s", count, document_id)

    return count
