"""Runtime health checks for the SQL + Qdrant stores.

Every value is measured on the live objects passed in; nothing is hardcoded. The
checks only read: nothing is created, repaired or deleted."""

from __future__ import annotations

import time
from collections import Counter
from typing import Any


def _timed(action):
    started = time.perf_counter()
    value = action()
    return value, round((time.perf_counter() - started) * 1000, 1)


def database_health(sql, vectors, embedder, *, search_test: bool = True) -> dict[str, Any]:
    report: dict[str, Any] = {
        "backend": getattr(vectors, "backend", "unknown"),
        "location": getattr(vectors, "location", ""),
        "api_key_configured": getattr(vectors, "api_key_configured", None),
        "embedding_model": getattr(embedder, "model_name", type(embedder).__name__),
        "embedding_dimension": getattr(embedder, "dimension", None),
        "collection": getattr(vectors, "collection_name", None),
    }
    client = vectors.client

    # 1. Connectivity: a real request to Qdrant.
    try:
        listed, report["connection_latency_ms"] = _timed(client.get_collections)
    except Exception as error:  # noqa: BLE001 - reported, not hidden
        report.update(
            connected=False,
            connection_error=f"{type(error).__name__}: {str(error)[:200]}",
            sync_status="unknown",
        )
        return report
    report["connected"] = True
    report["collections"] = sorted(collection.name for collection in listed.collections)

    # 2. Collection configuration and exact point count.
    if report["collection"] not in report["collections"]:
        report.update(collection_exists=False, sync_status="collection_missing")
        return report
    report["collection_exists"] = True
    info = client.get_collection(report["collection"])
    params = info.config.params.vectors
    report["vector_size"] = getattr(params, "size", None)
    distance = getattr(params, "distance", None)
    report["distance"] = getattr(distance, "value", str(distance))
    report["dimension_match"] = report["vector_size"] == report["embedding_dimension"]
    report["vector_count"] = client.count(report["collection"], exact=True).count

    # 3. SQL side.
    with sql.connect() as db:
        documents = {row["id"]: row["name"] for row in db.execute("SELECT id, name FROM documents")}
        chunk_rows = db.execute("SELECT id, document_id FROM chunks").fetchall()
    sql_chunks = {str(row["id"]): str(row["document_id"]) for row in chunk_rows}
    report["sql_documents"] = len(documents)
    report["sql_chunks"] = len(sql_chunks)

    # 4. Cross-check every point against SQL.
    points = vectors.all_point_payloads()
    payload_chunk_ids = Counter(str(payload.get("chunk_id")) for payload in points.values())
    missing = sorted(set(sql_chunks) - set(points))
    orphaned = sorted(
        point_id
        for point_id, payload in points.items()
        if str(payload.get("document_id")) not in documents
    )
    stale = sorted(
        point_id
        for point_id, payload in points.items()
        if point_id not in sql_chunks and str(payload.get("document_id")) in documents
    )
    mismatched = sorted(
        point_id
        for point_id, payload in points.items()
        if point_id in sql_chunks
        and (
            str(payload.get("chunk_id")) != point_id
            or str(payload.get("document_id")) != sql_chunks[point_id]
        )
    )
    duplicates = sorted(chunk_id for chunk_id, count in payload_chunk_ids.items() if count > 1)
    report.update(
        missing_vectors=len(missing),
        orphaned_vectors=len(orphaned),
        stale_vectors=len(stale),
        payload_mismatches=len(mismatched),
        duplicate_payload_chunk_ids=len(duplicates),
        examples={
            "missing": missing[:5],
            "orphaned": orphaned[:5],
            "stale": stale[:5],
            "mismatched": mismatched[:5],
            "duplicates": duplicates[:5],
        },
    )
    per_document = []
    for document_id, name in documents.items():
        expected = {cid for cid, did in sql_chunks.items() if did == document_id}
        stored = {pid for pid, p in points.items() if str(p.get("document_id")) == document_id}
        per_document.append(
            {
                "document": name,
                "sql_chunks": len(expected),
                "vectors": len(stored),
                "missing": len(expected - stored),
                "extra": len(stored - expected),
            }
        )
    report["per_document"] = per_document
    problems = (
        report["missing_vectors"]
        + report["orphaned_vectors"]
        + report["stale_vectors"]
        + report["payload_mismatches"]
        + report["duplicate_payload_chunk_ids"]
    )
    if not report["dimension_match"]:
        report["sync_status"] = "dimension_mismatch"
    elif problems == 0 and report["vector_count"] == report["sql_chunks"]:
        report["sync_status"] = "synchronized"
    else:
        report["sync_status"] = "out_of_sync"

    # 5. A real dense search, straight against Qdrant (no lexical stage involved).
    if search_test:
        report["search_test"] = dense_search_test(sql, vectors, embedder, sql_chunks)
    return report


def probe_configured_backend(url: str, api_key: str | None, collection: str) -> dict[str, Any]:
    """Read-only check of the Qdrant server named in the configuration (e.g. QDRANT_URL)
    when the running app uses another backend. Never creates or modifies anything."""
    from urllib.parse import urlparse

    from qdrant_client import QdrantClient

    host = urlparse(url).hostname or ""
    result: dict[str, Any] = {
        "backend": "cloud" if host.endswith(".cloud.qdrant.io") else "server",
        "location": f"{urlparse(url).scheme}://{host}",
        "api_key_configured": bool(api_key),
    }
    try:
        client = QdrantClient(url=url, api_key=api_key or None, timeout=15)
        listed, result["connection_latency_ms"] = _timed(client.get_collections)
    except Exception as error:  # noqa: BLE001 - reported
        message = str(error)
        if api_key:
            message = message.replace(api_key, "[redacted]")
        result.update(connected=False, error=f"{type(error).__name__}: {message[:200]}")
        if "403" in message or "forbidden" in message.lower():
            result["diagnosis"] = (
                "403 Forbidden: Qdrant Cloud rejects requests without a valid api-key "
                "(including /healthz). Check QDRANT_API_KEY."
            )
        return result
    names = sorted(item.name for item in listed.collections)
    result.update(connected=True, collections=names)
    result["vector_count"] = (
        client.count(collection, exact=True).count if collection in names else None
    )
    client.close()
    return result


def dense_search_test(sql, vectors, embedder, sql_chunks: dict[str, str]) -> dict[str, Any]:
    """Embed the text of one stored chunk, search Qdrant with it, and check that the
    hits are real SQL chunks and that the chunk finds itself (self-retrieval)."""
    if not sql_chunks:
        return {"ran": False, "reason": "no_sql_chunks"}
    with sql.connect() as db:
        row = db.execute(
            "SELECT c.id, c.document_id, c.text, d.name FROM chunks c "
            "JOIN documents d ON d.id = c.document_id ORDER BY c.document_id, c.position "
            "LIMIT 1 OFFSET ?",
            (len(sql_chunks) // 2,),
        ).fetchone()
    probe_id = str(row["id"])
    vector, embed_ms = _timed(lambda: embedder.query(row["text"]))
    hits, search_ms = _timed(lambda: vectors.search(vector, limit=5))
    hit_ids = [chunk_id for chunk_id, _ in hits]
    raw = vectors.client.retrieve(
        vectors.collection_name, ids=[probe_id], with_vectors=True, with_payload=True
    )
    stored_dimension = len(raw[0].vector) if raw and raw[0].vector is not None else None
    return {
        "ran": True,
        "probe_document": row["name"],
        "probe_chunk_id": probe_id,
        "embedding_ms": embed_ms,
        "qdrant_search_ms": search_ms,
        "hits": [
            {"chunk_id": chunk_id, "score": round(score, 4), "in_sql": chunk_id in sql_chunks}
            for chunk_id, score in hits
        ],
        "all_hits_in_sql": all(chunk_id in sql_chunks for chunk_id in hit_ids),
        "self_retrieved_rank": hit_ids.index(probe_id) + 1 if probe_id in hit_ids else None,
        "probe_point_found": bool(raw),
        "stored_vector_dimension": stored_dimension,
        "passed": bool(hits)
        and probe_id in hit_ids[:1]
        and all(chunk_id in sql_chunks for chunk_id in hit_ids),
    }
