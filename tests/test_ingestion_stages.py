"""Mocked tests: explicit ingestion stages, optional semantic analysis, cache, intents."""

import io
import urllib.error

import numpy as np
import pytest

from pyxon_parser.intents import GLOBAL_INTENTS, QueryIntent, QueryIntentRouter
from pyxon_parser.models import ConceptInsight, SemanticSummary
from pyxon_parser.pipeline import INGESTION_STAGES, DocumentPipeline, IngestionError
from pyxon_parser.semantic import SemanticAnalyzer
from pyxon_parser.storage import SQLStore

VOCALIZED = (
    "كانَ لِلذِّئْبِ حَدِيقَةٌ صَغِيرَةٌ وَرِثَها عَنْ أُمِّهِ، وكانَ يَزْرَعُ فِيها كَثِيرًا مِنَ الْكُرُنْبِ.\n\n"
    "وَبَحَثَ الذِّئْبُ فِي أَرْضِ الْحَدِيقَةِ، فَرَأَى آثارَ أَقْدَامِ الْأَرْنَبِ."
)


class FakeEmbedder:
    dimension = 3

    def documents(self, texts):
        return np.asarray([[1.0, 0.0, 0.0] for _ in texts], dtype=np.float32)

    def query(self, text):
        return np.asarray([1.0, 0.0, 0.0], dtype=np.float32)


class FakeVectors:
    def __init__(self):
        self.points: dict[str, str] = {}

    def upsert(self, chunks, vectors):
        self.points.update({chunk.id: chunk.document_id for chunk in chunks})

    def delete_document(self, document_id):
        self.points = {k: v for k, v in self.points.items() if v != document_id}

    def point_ids(self, document_id):
        return {k for k, v in self.points.items() if v == document_id}

    def search(self, vector, limit=10, document_id=None):
        ids = [k for k, v in self.points.items() if document_id in (None, v)]
        return [(chunk_id, 1.0 - index * 0.01) for index, chunk_id in enumerate(ids[:limit])]


def invalid_key(*_a, **_k):
    raise urllib.error.HTTPError(
        "https://example.test/v1/chat/completions",
        401,
        "Unauthorized",
        {},
        io.BytesIO(b'{"error": {"code": "invalid_api_key", "message": "bad key"}}'),
    )


def make_pipeline(tmp_path, analyzer=None, vectors=None):
    return DocumentPipeline(
        embedder=FakeEmbedder(),
        sql=SQLStore(tmp_path / "stages.db"),
        vectors=vectors or FakeVectors(),
        semantic_analyzer=analyzer or SemanticAnalyzer(model=""),
    )


def remote(requester=invalid_key):
    return SemanticAnalyzer(
        model="test-model",
        base_url="https://example.test/v1",
        api_key="k",
        requester=requester,
    )


def fake_summary(model="test-model"):
    return SemanticSummary(
        title="t",
        author=None,
        concepts=(
            ConceptInsight("الكرنب", "ما يزرعه الذئب", (1,), ("يزرع فيها كثيرا من الكرنب",)),
        ),
        core_idea="الذئب يرعى حديقته",
        model=model,
        status="complete",
    )


def test_every_stage_is_reported_on_success(tmp_path):
    result = make_pipeline(tmp_path).ingest("story.txt", VOCALIZED.encode())

    assert list(result.stage_statuses) == list(INGESTION_STAGES)
    for stage in ("extraction", "structure", "chunking", "sql_storage", "vector_indexing"):
        assert result.stage_statuses[stage]["status"] == "ok", stage
    assert result.stage_statuses["semantic_analysis"]["status"] == "skipped"
    final = result.stage_statuses["final_validation"]
    assert final["status"] == "ok"
    assert final["sql_chunks"] == final["vector_points"] == result.chunks_created


def test_semantic_failure_keeps_the_document_indexed(tmp_path):
    pipeline = make_pipeline(tmp_path, remote(invalid_key))

    result = pipeline.ingest("story.txt", VOCALIZED.encode())

    semantic = result.stage_statuses["semantic_analysis"]
    assert semantic["status"] == "failed"
    assert semantic["error"]["kind"] == "invalid_api_key"
    assert result.indexed
    assert result.stage_statuses["vector_indexing"]["status"] == "ok"
    assert result.stage_statuses["final_validation"]["status"] == "ok"
    assert pipeline.sql.chunk_count(result.document_id) == result.chunks_created
    assert pipeline.search("الكرنب", limit=3)


def test_unexpected_semantic_exception_is_classified_not_raised(tmp_path, monkeypatch):
    analyzer = remote()
    monkeypatch.setattr(
        analyzer, "analyze_document", lambda *_a, **_k: (_ for _ in ()).throw(KeyError("x"))
    )
    result = make_pipeline(tmp_path, analyzer).ingest("story.txt", VOCALIZED.encode())

    assert result.stage_statuses["semantic_analysis"]["error"]["kind"] == "unknown"
    assert result.indexed


def test_required_stage_failure_raises_with_stage_statuses(tmp_path):
    class BrokenVectors(FakeVectors):
        def upsert(self, chunks, vectors):
            raise RuntimeError("qdrant down")

    with pytest.raises(IngestionError) as caught:
        make_pipeline(tmp_path, vectors=BrokenVectors()).ingest("story.txt", VOCALIZED.encode())

    assert caught.value.stage == "vector_indexing"
    assert caught.value.stages["sql_storage"]["status"] == "ok"
    assert caught.value.stages["vector_indexing"]["status"] == "failed"
    assert caught.value.stages["vector_indexing"]["error_type"] == "RuntimeError"


def test_semantic_retry_uses_stored_chunks_and_cache(tmp_path, monkeypatch):
    analyzer = remote(invalid_key)
    pipeline = make_pipeline(tmp_path, analyzer)
    result = pipeline.ingest("story.txt", VOCALIZED.encode())
    assert result.stage_statuses["semantic_analysis"]["status"] == "failed"

    calls = []

    def analyze_document(document, chunks):
        calls.append(len(chunks))
        return fake_summary()

    monkeypatch.setattr(analyzer, "analyze_document", analyze_document)
    monkeypatch.setattr(
        pipeline.parser, "parse", lambda *_a, **_k: pytest.fail("retry must not re-parse")
    )

    first = pipeline.document_analysis(result.document_id)
    second = pipeline.document_analysis(result.document_id)
    forced = pipeline.document_analysis(result.document_id, force=True)

    assert (first["cache"], second["cache"], forced["cache"]) == ("miss", "hit", "miss")
    assert calls == [result.chunks_created, result.chunks_created]
    assert pipeline.cached_document_analysis(result.document_id)["core_idea"] == "الذئب يرعى حديقته"


def test_cache_key_changes_with_model_and_prompt_configuration(tmp_path, monkeypatch):
    pipeline = make_pipeline(tmp_path, remote())
    pipeline.semantic_analyzer.analyze_document = lambda *_a, **_k: fake_summary()
    result = pipeline.ingest("story.txt", VOCALIZED.encode())
    record = pipeline.sql.document_record(result.document_id)
    key = pipeline.semantic_cache_key(record)

    pipeline.semantic_analyzer.model = "other-model"
    assert pipeline.semantic_cache_key(record) != key
    assert pipeline.cached_document_analysis(result.document_id) is None  # no reuse
    pipeline.semantic_analyzer.model = "test-model"
    monkeypatch.setenv("SEMANTIC_SECTION_CHARS", "999")
    assert pipeline.semantic_cache_key(record) != key


def test_local_results_are_never_served_as_the_model_analysis(tmp_path):
    local = make_pipeline(tmp_path)
    result = local.ingest("story.txt", VOCALIZED.encode())
    assert local.cached_document_analysis(result.document_id) is None

    upgraded = make_pipeline(tmp_path, remote(), vectors=local.vectors)
    assert upgraded.cached_document_analysis(result.document_id) is None


def test_diacritics_are_preserved_through_ingestion(tmp_path):
    pipeline = make_pipeline(tmp_path)
    result = pipeline.ingest("story.txt", VOCALIZED.encode())

    stored = " ".join(row["text"] for row in pipeline.sql.document_chunks(result.document_id))
    assert "يَزْرَعُ فِيها كَثِيرًا مِنَ الْكُرُنْبِ" in stored
    assert "أَقْدَامِ الْأَرْنَبِ" in stored


def test_global_question_uses_document_analysis_not_top_k(tmp_path):
    analyzer = remote()
    pipeline = make_pipeline(tmp_path, analyzer)
    analyzer.analyze_document = lambda *_a, **_k: fake_summary()
    result = pipeline.ingest("story.txt", VOCALIZED.encode())

    answer, _results, intent = pipeline.respond("إيش فكرة الكتاب؟", document_id=result.document_id)

    assert intent == QueryIntent.CENTRAL_IDEA
    assert "الذئب يرعى حديقته" in answer.text
    assert answer.diagnostics["document_analysis"]["cache"] == "hit"


def test_global_question_reports_model_failure_in_arabic(tmp_path):
    pipeline = make_pipeline(tmp_path, remote(invalid_key))
    result = pipeline.ingest("story.txt", VOCALIZED.encode())

    answer, _results, _intent = pipeline.respond("لخص المستند", document_id=result.document_id)

    assert answer.status.value == "model_unavailable"
    assert "مفتاح API" in answer.text


@pytest.mark.parametrize(
    ("question", "intent"),
    [
        ("إيش فكرة الكتاب؟", QueryIntent.CENTRAL_IDEA),
        ("وش فكرة القصة", QueryIntent.CENTRAL_IDEA),
        ("ما المغزى من القصة؟", QueryIntent.CENTRAL_IDEA),
        ("ما الفكرة المحورية في المستند؟", QueryIntent.CENTRAL_IDEA),
        ("What is the main idea of the book?", QueryIntent.CENTRAL_IDEA),
        ("لخص المستند", QueryIntent.DOCUMENT_SUMMARY),
        ("اختصر لي القصة", QueryIntent.DOCUMENT_SUMMARY),
        ("اعطني الزبدة", QueryIntent.DOCUMENT_SUMMARY),
        ("Summarize the document", QueryIntent.DOCUMENT_SUMMARY),
        ("إيش أهم الأفكار؟", QueryIntent.KEY_CONCEPTS),
        ("ما المفاهيم الأساسية؟", QueryIntent.KEY_CONCEPTS),
        ("What are the key concepts?", QueryIntent.KEY_CONCEPTS),
    ],
)
def test_global_intents_in_msa_colloquial_and_english(question, intent):
    assert QueryIntentRouter().route(question) == intent
    assert intent in GLOBAL_INTENTS


@pytest.mark.parametrize(
    "question", ["ماذا كان يزرع الذئب؟", "من هو بطرس الأكبر؟", "كم عدد صفحات المستند؟"]
)
def test_specific_questions_are_not_routed_document_wide(question):
    assert QueryIntentRouter().route(question) not in GLOBAL_INTENTS
