"""Health checks against a REAL embedded Qdrant (temp folder) + SQLite. No network."""

import hashlib
import uuid

import numpy as np
import pytest
from qdrant_client import models

from pyxon_parser.health import database_health
from pyxon_parser.pipeline import DocumentPipeline
from pyxon_parser.semantic import SemanticAnalyzer
from pyxon_parser.storage import SQLStore, VectorStore

TEXT = "\n\n".join(
    [
        "كان للذئب حديقة صغيرة ورثها عن أمه، وكان يزرع فيها كثيرا من الكرنب. " * 5,
        "وبحث الذئب في أرض الحديقة، فرأى آثار أقدام الأرنب الذي دخلها. " * 5,
        "فانخدع الذئب بحيلة الأرنب ثم ألقاه على الشوك فنجا الأرنب. " * 5,
    ]
)


class HashEmbedder:
    """Deterministic 16-d embeddings: identical text -> identical vector."""

    dimension = 16
    model_name = "hash-test-embedder"

    def _vector(self, text):
        digest = hashlib.sha256(text.encode()).digest()
        vector = np.frombuffer(digest[:16], dtype=np.uint8).astype(np.float32) + 1.0
        return vector / np.linalg.norm(vector)

    def documents(self, texts):
        return np.asarray([self._vector(text) for text in texts], dtype=np.float32)

    def query(self, text):
        return self._vector(text)


@pytest.fixture
def stores(tmp_path, monkeypatch):
    monkeypatch.delenv("QDRANT_URL", raising=False)
    monkeypatch.setenv("QDRANT_PATH", str(tmp_path / "qdrant"))
    embedder = HashEmbedder()
    vectors = VectorStore(embedder.dimension)
    sql = SQLStore(tmp_path / "health.db")
    pipeline = DocumentPipeline(
        embedder=embedder, sql=sql, vectors=vectors, semantic_analyzer=SemanticAnalyzer(model="")
    )
    result = pipeline.ingest("story.txt", TEXT.encode())
    yield pipeline, result
    vectors.client.close()


def test_synchronized_store_passes_every_check(stores):
    pipeline, result = stores

    report = database_health(pipeline.sql, pipeline.vectors, pipeline.embedder)

    assert report["backend"] == "embedded" and report["connected"]
    assert report["collections"] == ["document_chunks"]
    assert report["vector_count"] == report["sql_chunks"] == result.chunks_created
    assert report["vector_size"] == report["embedding_dimension"] == 16
    assert report["distance"] == "Cosine"
    assert report["sync_status"] == "synchronized"
    search = report["search_test"]
    assert search["passed"] and search["self_retrieved_rank"] == 1
    assert search["stored_vector_dimension"] == 16


def test_missing_orphaned_and_stale_vectors_are_detected(stores):
    pipeline, result = stores
    client, name = pipeline.vectors.client, pipeline.vectors.collection_name
    chunk_ids = [str(row["id"]) for row in pipeline.sql.document_chunks(result.document_id)]
    client.delete(name, points_selector=models.PointIdsList(points=[chunk_ids[0]]), wait=True)
    vector = [1.0] + [0.0] * 15
    orphan, stale = str(uuid.uuid4()), str(uuid.uuid4())
    client.upsert(
        name,
        points=[
            models.PointStruct(
                id=orphan, vector=vector, payload={"chunk_id": orphan, "document_id": "gone"}
            ),
            models.PointStruct(
                id=stale,
                vector=vector,
                payload={"chunk_id": stale, "document_id": result.document_id},
            ),
        ],
        wait=True,
    )

    report = database_health(pipeline.sql, pipeline.vectors, pipeline.embedder, search_test=False)

    assert report["missing_vectors"] == 1 and report["examples"]["missing"] == [chunk_ids[0]]
    assert report["orphaned_vectors"] == 1 and report["examples"]["orphaned"] == [orphan]
    assert report["stale_vectors"] == 1 and report["examples"]["stale"] == [stale]
    assert report["sync_status"] == "out_of_sync"


def test_vectors_persist_after_reopening_the_store(stores, tmp_path):
    pipeline, result = stores
    pipeline.vectors.client.close()  # simulate an application restart

    reopened = VectorStore(16)
    try:
        assert reopened.client.count(reopened.collection_name, exact=True).count == (
            result.chunks_created
        )
        assert reopened.point_ids(result.document_id) == {
            str(row["id"]) for row in pipeline.sql.document_chunks(result.document_id)
        }
    finally:
        reopened.client.close()


def test_empty_dense_result_is_traced_not_silent(stores):
    pipeline, result = stores
    pipeline.vectors.delete_document(result.document_id)

    answer, results, _ = pipeline.respond("ماذا كان يزرع الذئب؟", document_id=result.document_id)

    assert results and all(item.dense_rank is None for item in results)
    assert answer.diagnostics["dense_degraded"] is True
    assert answer.diagnostics["dense_hits"] == 0


def test_qdrant_failure_is_raised_not_hidden(stores):
    pipeline, result = stores
    pipeline.vectors.client.close()

    with pytest.raises(Exception):  # noqa: B017 - any Qdrant error must surface
        pipeline.search("الكرنب", document_id=result.document_id)


def test_cloud_backend_is_reported_without_the_key(monkeypatch):
    calls = {}

    class FakeClient:
        def __init__(self, **kwargs):
            calls.update(kwargs)

        def collection_exists(self, _name):
            return True

        def get_collection(self, _name):
            return type("Info", (), {"payload_schema": {}})()

        def create_payload_index(self, **kwargs):
            calls["payload_index"] = kwargs["field_name"]

    monkeypatch.setattr("pyxon_parser.storage.QdrantClient", FakeClient)
    monkeypatch.setenv("QDRANT_URL", "https://abc-123.eu-central-1-0.aws.cloud.qdrant.io:6333")
    monkeypatch.setenv("QDRANT_API_KEY", "secret-key-value")

    store = VectorStore(16)

    assert store.backend == "cloud"
    assert store.location == "https://abc-123.eu-central-1-0.aws.cloud.qdrant.io"
    assert store.api_key_configured is True
    assert "secret-key-value" not in repr(vars(store).get("location"))
    assert calls["api_key"] == "secret-key-value"
    assert calls["payload_index"] == "document_id"
