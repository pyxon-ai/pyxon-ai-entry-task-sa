"""Regression tests for the performance work: analysis cache survives re-ingestion, vectors
are reused for unchanged chunks, stale analyses are never served, and section requests use
bounded parallelism with retries only for transient errors."""

import io
import json
import threading
import time
import urllib.error

import numpy as np
import pytest

from pyxon_parser.chunking import IntelligentChunker
from pyxon_parser.document_analysis import HierarchicalDocumentAnalyzer, Section
from pyxon_parser.llm_client import LLMClient, ProviderError, _retry_after_seconds
from pyxon_parser.models import ConceptInsight, SemanticSummary
from pyxon_parser.pipeline import DocumentPipeline
from pyxon_parser.semantic import SemanticAnalyzer
from pyxon_parser.storage import SQLStore

PARAGRAPH = (
    "كانَ لِلذِّئْبِ حَدِيقَةٌ صَغِيرَةٌ وَرِثَها عَنْ أُمِّهِ، وكانَ يَزْرَعُ فِيها كَثِيرًا مِنَ الْكُرُنْبِ "
    "وَيَسْقِيها كُلَّ صَباحٍ قَبْلَ أَنْ تَشْتَدَّ حَرارَةُ الشَّمْسِ فَوْقَ الْوادِي."
)
TEXT = "\n\n".join(f"{PARAGRAPH} ({index})" for index in range(12))


class CountingEmbedder:
    dimension = 3
    model_name = "fake-embedder"

    def __init__(self):
        self.embedded = 0

    def documents(self, texts):
        self.embedded += len(texts)
        return np.asarray([[1.0, 0.0, 0.0] for _ in texts], dtype=np.float32)

    def query(self, text):
        return np.asarray([1.0, 0.0, 0.0], dtype=np.float32)


class FakeVectors:
    def __init__(self):
        self.points: dict[str, str] = {}
        self.upserts = 0

    def upsert(self, chunks, vectors):
        self.upserts += 1
        self.points.update({chunk.id: chunk.document_id for chunk in chunks})

    def delete_document(self, document_id):
        self.points = {k: v for k, v in self.points.items() if v != document_id}

    def point_ids(self, document_id):
        return {k for k, v in self.points.items() if v == document_id}

    def search(self, vector, limit=10, document_id=None):
        ids = [k for k, v in self.points.items() if document_id in (None, v)]
        return [(chunk_id, 1.0 - index * 0.01) for index, chunk_id in enumerate(ids[:limit])]


def summary():
    return SemanticSummary(
        title="t",
        author=None,
        concepts=(ConceptInsight("الكرنب", "ما يزرعه الذئب", (1,), ("يزرع فيها كثيرا",)),),
        core_idea="الذئب يرعى حديقته",
        model="test-model",
        status="complete",
    )


def pipeline(tmp_path, *, vectors=None, embedder=None, chunker=None, calls=None):
    analyzer = SemanticAnalyzer(model="test-model", base_url="https://example.test/v1", api_key="k")

    def analyze_document(_document, chunks):
        if calls is not None:
            calls.append(len(chunks))
        return summary()

    analyzer.analyze_document = analyze_document
    return DocumentPipeline(
        embedder=embedder or CountingEmbedder(),
        sql=SQLStore(tmp_path / "perf.db"),
        vectors=vectors if vectors is not None else FakeVectors(),
        semantic_analyzer=analyzer,
        chunker=chunker,
    )


# ------------------------------------------------------------------ cache and reuse
def test_reingesting_identical_content_reuses_analysis_and_vectors(tmp_path):
    calls: list[int] = []
    vectors, embedder = FakeVectors(), CountingEmbedder()
    first_pipeline = pipeline(tmp_path, vectors=vectors, embedder=embedder, calls=calls)
    first = first_pipeline.ingest("story.txt", TEXT.encode())
    embedded_once = embedder.embedded

    # A new pipeline object over the same SQL file and vector store: an app restart.
    restarted = pipeline(tmp_path, vectors=vectors, embedder=embedder, calls=calls)
    second = restarted.ingest("story.txt", TEXT.encode())

    assert first.document_id == second.document_id
    assert calls == [first.chunks_created]  # the model was asked exactly once
    assert first.stage_statuses["semantic_analysis"]["cache"] == "miss"
    assert second.stage_statuses["semantic_analysis"]["cache"] == "hit"
    assert second.semantic_summary.core_idea == "الذئب يرعى حديقته"
    assert second.stage_statuses["vector_indexing"]["reused_existing_vectors"] is True
    assert embedder.embedded == embedded_once  # nothing re-embedded
    assert vectors.upserts == 1  # nothing re-written
    assert second.stage_statuses["final_validation"]["status"] == "ok"


def test_rechunked_document_is_reembedded_and_not_served_a_stale_analysis(tmp_path):
    calls: list[int] = []
    vectors, embedder = FakeVectors(), CountingEmbedder()
    first = pipeline(tmp_path, vectors=vectors, embedder=embedder, calls=calls).ingest(
        "story.txt", TEXT.encode()
    )
    smaller = IntelligentChunker(target_chars=400, overlap_chars=40)
    rechunked = pipeline(
        tmp_path, vectors=vectors, embedder=embedder, chunker=smaller, calls=calls
    ).ingest("story.txt", TEXT.encode())

    assert rechunked.chunks_created != first.chunks_created
    assert rechunked.stage_statuses["vector_indexing"]["reused_existing_vectors"] is False
    assert rechunked.stage_statuses["semantic_analysis"]["cache"] == "miss"
    assert calls == [first.chunks_created, rechunked.chunks_created]
    assert len(vectors.point_ids(first.document_id)) == rechunked.chunks_created


def test_missing_vectors_are_rebuilt_even_when_chunks_are_unchanged(tmp_path):
    vectors, embedder = FakeVectors(), CountingEmbedder()
    first = pipeline(tmp_path, vectors=vectors, embedder=embedder).ingest(
        "story.txt", TEXT.encode()
    )
    vectors.delete_document(first.document_id)  # e.g. a fresh Qdrant collection

    again = pipeline(tmp_path, vectors=vectors, embedder=embedder).ingest(
        "story.txt", TEXT.encode()
    )

    assert again.stage_statuses["vector_indexing"]["reused_existing_vectors"] is False
    assert len(vectors.point_ids(first.document_id)) == again.chunks_created


def test_changed_embedding_model_forces_reembedding(tmp_path):
    vectors = FakeVectors()
    pipeline(tmp_path, vectors=vectors).ingest("story.txt", TEXT.encode())
    other = CountingEmbedder()
    other.model_name = "another-embedder"

    again = pipeline(tmp_path, vectors=vectors, embedder=other).ingest("story.txt", TEXT.encode())

    assert again.stage_statuses["vector_indexing"]["reused_existing_vectors"] is False
    assert other.embedded == again.chunks_created


def test_analysis_refresh_alone_does_not_reparse_or_reindex(tmp_path, monkeypatch):
    calls: list[int] = []
    vectors, embedder = FakeVectors(), CountingEmbedder()
    current = pipeline(tmp_path, vectors=vectors, embedder=embedder, calls=calls)
    result = current.ingest("story.txt", TEXT.encode())
    monkeypatch.setattr(current.parser, "parse", lambda *_a, **_k: pytest.fail("re-parsed"))
    embedded = embedder.embedded

    refreshed = current.document_analysis(result.document_id, force=True)

    assert refreshed["cache"] == "miss"
    assert calls == [result.chunks_created, result.chunks_created]
    assert embedder.embedded == embedded and vectors.upserts == 1


# ------------------------------------------------------------------ section requests
def _section(index):
    return Section(str(index), [], [], f"نص القسم {index}", ())


class _Reply:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def read(self):
        return json.dumps(self.payload, ensure_ascii=False).encode()


def _http_error(status, body=b"{}", headers=None):
    return urllib.error.HTTPError(
        "https://example.test/v1/chat/completions", status, "x", headers or {}, io.BytesIO(body)
    )


def _analyzer(requester, parallel=6):
    client = LLMClient(
        model="m",
        base_url="https://example.test/v1",
        api_key="k",
        timeout_seconds=5,
        requester=requester,
    )
    analyzer = HierarchicalDocumentAnalyzer(client, parallel_requests=parallel)
    analyzer.backoff_base_s = 0.0
    return analyzer


def test_parallel_sections_are_bounded_and_keep_their_order():
    active, peak, lock = [0], [0], threading.Lock()

    def requester(request, timeout):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.05)
        with lock:
            active[0] -= 1
        section = json.loads(request.data)["messages"][1]["content"].split()[1]
        content = json.dumps({"section_summary": f"ملخص {section}"}, ensure_ascii=False)
        return _Reply({"choices": [{"message": {"content": content}}]})

    results = _analyzer(requester, parallel=3)._run_sections([_section(i) for i in range(9)], [])

    assert peak[0] == 3
    assert list(results) == [str(i) for i in range(9)]
    assert all(results[str(i)]["section_summary"] == f"ملخص {i}" for i in range(9))


def test_default_parallelism_is_six_and_capped(monkeypatch):
    monkeypatch.delenv("SEMANTIC_PARALLEL_REQUESTS", raising=False)
    assert _analyzer(lambda *_a, **_k: None, parallel=None).parallel == 6
    assert _analyzer(lambda *_a, **_k: None, parallel=50).parallel == 8


def test_transient_errors_are_retried_and_permanent_errors_are_not():
    attempts = {"429": 0, "401": 0}

    def rate_limited_once(_request, timeout):
        attempts["429"] += 1
        if attempts["429"] == 1:
            raise _http_error(429)
        return _Reply({"choices": [{"message": {"content": '{"section_summary": "ok"}'}}]})

    def invalid_key(_request, timeout):
        attempts["401"] += 1
        raise _http_error(401, b'{"error": {"code": "invalid_api_key"}}')

    ok = _analyzer(rate_limited_once)._run_sections([_section(0)], [])
    failed = _analyzer(invalid_key)._run_sections([_section(0)], [])

    assert ok["0"]["section_summary"] == "ok" and attempts["429"] == 2
    assert failed["0"]["error"]["kind"] == "invalid_api_key" and attempts["401"] == 1


def test_retry_after_header_is_honoured(monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr("pyxon_parser.document_analysis.time.sleep", slept.append)
    calls = [0]

    def requester(_request, timeout):
        calls[0] += 1
        if calls[0] == 1:
            raise _http_error(429, headers={"Retry-After": "7"})
        return _Reply({"choices": [{"message": {"content": '{"section_summary": "ok"}'}}]})

    _analyzer(requester)._run_sections([_section(0)], [])

    assert slept and slept[0] >= 7.0


def test_retry_after_parsing_is_bounded():
    assert _retry_after_seconds({"Retry-After": "3"}) == 3.0
    assert _retry_after_seconds({"Retry-After": "9999"}) == 60.0
    assert _retry_after_seconds({"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}) is None
    assert _retry_after_seconds({}) is None


def test_provider_error_has_no_retry_after_by_default():
    assert ProviderError("rate_limited").retry_after is None


# ------------------------------------------------------------------ staged ingestion
def test_deferred_semantic_stage_indexes_first_and_runs_separately(tmp_path):
    calls: list[int] = []
    current = pipeline(tmp_path, calls=calls)

    result = current.ingest("story.txt", TEXT.encode(), run_semantic=False)

    assert result.stage_statuses["semantic_analysis"] == {"status": "deferred"}
    assert result.stage_statuses["final_validation"]["status"] == "ok"
    assert current.search("الكرنب", limit=2)  # searchable before any model request
    assert calls == []
    assert current.document_analysis(result.document_id)["cache"] == "miss"
    assert calls == [result.chunks_created]


def test_deferred_ingest_attaches_a_cached_analysis_without_requests(tmp_path):
    calls: list[int] = []
    vectors = FakeVectors()
    pipeline(tmp_path, vectors=vectors, calls=calls).ingest("story.txt", TEXT.encode())

    again = pipeline(tmp_path, vectors=vectors, calls=calls).ingest(
        "story.txt", TEXT.encode(), run_semantic=False
    )

    assert again.stage_statuses["semantic_analysis"]["cache"] == "hit"
    assert again.semantic_summary.core_idea == "الذئب يرعى حديقته"
    assert len(calls) == 1


def test_processing_timings_separate_retrieval_readiness_from_semantic_time():
    from pyxon_parser.pipeline import processing_timings

    base = {
        "extraction": {"status": "ok", "ms": 4000.0},
        "vector_indexing": {"status": "ok", "ms": 3000.0},
    }
    deferred = processing_timings({**base, "semantic_analysis": {"status": "deferred"}}, 9200.0)
    assert deferred["state"] == "semantic_pending"
    assert deferred["ready_for_retrieval_ms"] == deferred["total_ms"] == 9200.0

    separate = processing_timings(
        {**base, "semantic_analysis": {"status": "complete", "ms": 27200.0, "run": "separate"}},
        9200.0,
    )
    assert separate["ready_for_retrieval_ms"] == 9200.0
    assert separate["semantic_ms"] == 27200.0 and separate["total_ms"] == 36400.0
    assert separate["state"] == "semantic_complete" and separate["semantic_cache"] == "miss"

    inline = processing_timings(
        {**base, "semantic_analysis": {"status": "complete", "ms": 27200.0}}, 36400.0
    )
    assert inline["ready_for_retrieval_ms"] == 9200.0 and inline["total_ms"] == 36400.0

    cached = processing_timings(
        {**base, "semantic_analysis": {"status": "complete", "cache": "hit", "ms": 0.0}}, 4100.0
    )
    assert cached["state"] == "semantic_cached" and cached["semantic_cache"] == "hit"
    failed = processing_timings(
        {**base, "semantic_analysis": {"status": "failed", "ms": 500.0, "run": "separate"}}, 9200.0
    )
    assert failed["state"] == "semantic_failed" and failed["total_ms"] == 9700.0
    partial = processing_timings(
        {**base, "semantic_analysis": {"status": "partial", "ms": 20000.0}}, 30000.0
    )
    assert partial["state"] == "semantic_partial"
    assert set(partial["stage_ms"]) == {"extraction", "vector_indexing", "semantic_analysis"}
