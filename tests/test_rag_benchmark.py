"""Mocked (offline) tests for the dataset-driven benchmark: metrics, preflight, scoring."""

import json
import math

import numpy as np
import pytest

from pyxon_parser import rag_benchmark as rb
from pyxon_parser.chunking import IntelligentChunker
from pyxon_parser.pipeline import DocumentPipeline
from pyxon_parser.storage import SQLStore


# ------------------------------------------------------------------------- metrics
def test_metrics_are_undefined_not_zero_without_relevant_chunks():
    metrics = rb.retrieval_metrics(["a", "b"], set())

    assert all(value is None for value in metrics.values())
    summary = rb.mean_defined([None, None])
    assert summary["mean"] is None and summary["n"] == 0 and summary["not_applicable"] == 2


def test_metrics_with_multiple_relevant_chunks():
    ranked = ["x", "a", "y", "b", "z"]
    relevant = {"a", "b"}

    assert rb.precision_at_k(ranked, relevant, 1) == 0.0
    assert rb.precision_at_k(ranked, relevant, 5) == pytest.approx(2 / 5)
    assert rb.recall_at_k(ranked, relevant, 3) == pytest.approx(1 / 2)
    assert rb.recall_at_k(ranked, relevant, 5) == 1.0
    assert rb.hit_rate_at_k(ranked, relevant, 1) == 0.0
    assert rb.hit_rate_at_k(ranked, relevant, 3) == 1.0
    assert rb.reciprocal_rank(ranked, relevant) == pytest.approx(1 / 2)
    ideal = 1 + 1 / math.log2(3)
    assert rb.ndcg_at_k(ranked, relevant, 5) == pytest.approx(
        (1 / math.log2(3) + 1 / math.log2(5)) / ideal
    )


def test_duplicate_retrieved_ids_are_not_double_counted():
    ranked = ["a", "a", "a", "b"]

    assert rb.precision_at_k(ranked, {"a"}, 2) == pytest.approx(1 / 2)
    assert rb.recall_at_k(ranked, {"a", "c"}, 10) == pytest.approx(1 / 2)


def test_miss_scores_zero_when_relevance_is_defined():
    assert rb.reciprocal_rank(["x", "y"], {"a"}) == 0.0
    assert rb.ndcg_at_k(["x", "y"], {"a"}, 10) == 0.0


def test_mean_defined_ignores_undefined_values():
    summary = rb.mean_defined([1.0, None, 0.0])

    assert summary["mean"] == 0.5 and summary["n"] == 2 and summary["not_applicable"] == 1


# --------------------------------------------------------- relevance (chunk-id free)
def test_relevance_ignores_diacritics_and_punctuation():
    quote = "وكان يزرع فيها كثيرا من الكرنب"
    chunk = "كانَ لِلذِّئْبِ حَدِيقَةٌ، وكانَ يَزْرَعُ فِيها كَثِيرًا مِنَ الْكُرُنْبِ."

    assert rb.chunk_is_relevant(quote, chunk)
    assert not rb.chunk_is_relevant(quote, "نص آخر لا علاقة له بالحديقة.")


# ------------------------------------------------------------------- answer scoring
def _item(**overrides):
    base = dict(
        id="q",
        question="?",
        language="ar",
        type="factual",
        document="doc",
        answerable=True,
        expected_answer="",
        answer_keys=(("الكرنب", "كرنب"),),
        answer_keys_mode="all",
        evidence=(),
        dataset="t",
        category="t",
        split="development",
        verification="",
    )
    base.update(overrides)
    return rb.BenchmarkItem(**base)


def test_answer_keys_accept_inflected_and_clitic_forms():
    assert rb.answer_correct(_item(), "كان يزرع الكُرُنْبَ")
    assert rb.answer_correct(_item(answer_keys=(("لا",),)), "ولا تدعم المنصة MySQL")
    assert not rb.answer_correct(_item(), "كان يزرع القمح")


def test_answer_keys_any_mode():
    item = _item(answer_keys=(("الحيلة",), ("الذكاء",)), answer_keys_mode="any")

    assert rb.answer_correct(item, "نجا بالذكاء")


def test_unanswerable_item_is_correct_only_when_the_system_abstains():
    from pyxon_parser.models import AnswerStatus, GeneratedAnswer

    item = _item(answerable=False, answer_keys=(), type="unanswerable")
    abstained = GeneratedAnswer(
        "لم أجد", (), "local", answerable=False, status=AnswerStatus.NOT_FOUND_IN_DOCUMENT
    )
    hallucinated = GeneratedAnswer("عمره عشر سنوات", (1,), "local")

    assert rb.evaluate_answer(item, abstained, [], {})["correct"] is True
    assert rb.evaluate_answer(item, hallucinated, [], {})["correct"] is False


# ------------------------------------------------------------------------- preflight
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
        assert len(chunks) == len(vectors)
        self.points.update({chunk.id: chunk.document_id for chunk in chunks})

    def delete_document(self, document_id):
        self.points = {k: v for k, v in self.points.items() if v != document_id}

    def point_ids(self, document_id):
        return {k for k, v in self.points.items() if v == document_id}

    def search(self, vector, limit=10, document_id=None):
        ids = [k for k, v in self.points.items() if document_id in (None, v)]
        return [(chunk_id, 1.0 - index * 0.01) for index, chunk_id in enumerate(ids[:limit])]


STORY = "\n\n".join(
    [
        "كان للذئب حديقة صغيرة ورثها عن أمه، وكان يزرع فيها كثيرا من الكرنب. " * 6,
        "وبحث الذئب في أرض الحديقة، فرأى آثار أقدام الأرنب، فعرف أن جاره هو الذي دخلها. " * 6,
        "فانخدع الذئب بحيلة الأرنب وأسرع إليه، ثم ألقاه على الشوك فنجا الأرنب. " * 6,
    ]
)


def _pipeline(tmp_path, vectors=None, chunk_size=300):
    return DocumentPipeline(
        embedder=FakeEmbedder(),
        sql=SQLStore(tmp_path / "bench.db"),
        vectors=vectors or FakeVectors(),
        chunker=IntelligentChunker(target_chars=chunk_size, overlap_chars=0),
    )


def _dataset(tmp_path, sha):
    data = {
        "dataset": "unit",
        "split": "held_out",
        "category": "unit",
        "documents": [{"key": "story", "name": "story.txt", "sha256": sha}],
        "items": [
            {
                "id": "crop",
                "document": "story",
                "question": "ماذا كان يزرع الذئب؟",
                "type": "factual",
                "answer_keys": [["الكرنب"]],
                "evidence": [{"quote": "وكان يزرع فيها كثيرا من الكرنب"}],
            },
            {
                "id": "stale",
                "document": "story",
                "question": "؟",
                "type": "factual",
                "answer_keys": [["س"]],
                "evidence": [{"quote": "جملة غير موجودة إطلاقا في هذا النص المرجعي"}],
            },
            {
                "id": "no_keys",
                "document": "story",
                "question": "؟",
                "type": "factual",
                "evidence": [{"quote": "فرأى آثار أقدام الأرنب"}],
            },
            {"id": "missing_doc", "document": "ghost", "question": "؟", "type": "factual"},
        ],
    }
    path = tmp_path / "unit.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return rb.load_datasets([path])


def test_preflight_is_invalid_when_no_benchmark_document_is_indexed(tmp_path):
    pipeline = _pipeline(tmp_path)
    documents, items, _ = _dataset(tmp_path, "0" * 64)

    report = rb.run_benchmark(pipeline, documents, items, answers=False)

    assert report["status"] == "invalid"
    assert report["metrics"] is None  # never a table of zeros
    assert report["preflight"]["excluded_by_reason"]["dataset_mismatch"] == 4
    assert "غير صالح" in report["message"]


def test_preflight_classifies_each_item(tmp_path):
    pipeline = _pipeline(tmp_path)
    result = pipeline.ingest("story.txt", STORY.encode())
    sha = pipeline.sql.document_record(result.document_id)["sha256"]
    documents, items, _ = _dataset(tmp_path, sha)

    check = rb.preflight(pipeline, documents, items)

    statuses = {key: value["status"] for key, value in check["items"].items()}
    assert statuses == {
        "crop": "ok",
        "stale": "stale_annotation",
        "no_keys": "missing_annotation",
        "missing_doc": "dataset_mismatch",
    }
    assert check["status"] == "partial"
    assert check["documents"]["story"]["status"] == "ok"
    assert check["documents"]["story"]["sql_chunks"] == check["documents"]["story"]["vector_points"]


def test_preflight_detects_sql_vector_inconsistency(tmp_path):
    vectors = FakeVectors()
    pipeline = _pipeline(tmp_path, vectors)
    result = pipeline.ingest("story.txt", STORY.encode())
    sha = pipeline.sql.document_record(result.document_id)["sha256"]
    vectors.points.pop(next(iter(vectors.points)))
    documents, items, _ = _dataset(tmp_path, sha)

    check = rb.preflight(pipeline, documents, items)

    assert check["documents"]["story"]["status"] == "index_inconsistent"
    assert check["documents"]["story"]["chunks_without_vectors"] == 1
    assert check["items"]["crop"]["status"] == "missing_index_data"


def test_annotations_survive_a_different_chunking(tmp_path):
    """Evidence is a source quote, not a chunk id: re-chunking keeps it measurable."""
    found = []
    for size in (200, 600):
        workdir = tmp_path / str(size)
        workdir.mkdir()
        pipeline = _pipeline(workdir, chunk_size=size)
        result = pipeline.ingest("story.txt", STORY.encode())
        sha = pipeline.sql.document_record(result.document_id)["sha256"]
        documents, items, _ = _dataset(workdir, sha)
        check = rb.preflight(pipeline, documents, items)
        found.append((result.chunks_created, check["items"]["crop"]["status"]))

    assert found[0][0] != found[1][0]
    assert [status for _, status in found] == ["ok", "ok"]


def test_single_chunk_documents_are_excluded_from_retrieval_metrics(tmp_path):
    pipeline = _pipeline(tmp_path, chunk_size=5000)
    result = pipeline.ingest("story.txt", STORY.encode())
    assert result.chunks_created == 1
    sha = pipeline.sql.document_record(result.document_id)["sha256"]
    documents, items, _ = _dataset(tmp_path, sha)

    report = rb.run_benchmark(pipeline, documents, items, answers=False)

    crop = report["preflight"]["items"]["crop"]
    assert crop["retrieval_evaluable"] is False
    assert crop["retrieval_excluded_reason"] == "single_chunk_document"
    assert report["metrics"]["retrieval"] == {}


def test_benchmark_rows_carry_diagnostics_and_failure_class(tmp_path):
    pipeline = _pipeline(tmp_path)
    result = pipeline.ingest("story.txt", STORY.encode())
    sha = pipeline.sql.document_record(result.document_id)["sha256"]
    documents, items, _ = _dataset(tmp_path, sha)

    report = rb.run_benchmark(pipeline, documents, items, answers=True)

    row = next(row for row in report["items"] if row["id"] == "crop")
    assert set(row["retrieval"]) == {"dense", "sparse", "hybrid", "hybrid_reranked"}
    assert row["relevant_chunks"]
    assert row["failure"] in {
        "ok",
        "retrieval_failure",
        "reranking_failure",
        "answer_generation_failure",
        "citation_failure",
    }
    assert row["answer"]["text"]
    assert report["metrics"]["retrieval"]["hybrid"]["mrr"]["n"] == 1


def test_shipped_datasets_are_well_formed():
    documents, items, meta = rb.load_datasets()

    assert {entry["split"] for entry in meta} == {"development", "held_out"}
    assert len({item.id for item in items}) == len(items)
    for item in items:
        assert item.document in documents, item.id
        if item.answerable and item.type not in rb.DOCUMENT_WIDE_TYPES:
            assert item.evidence and item.answer_keys, item.id
        if not item.answerable:
            assert not item.answer_keys, item.id
    assert any(not item.answerable for item in items)


def test_failure_class_follows_the_reranked_production_mode():
    from types import SimpleNamespace

    item = SimpleNamespace(answerable=True)
    miss = {"metrics": {"hit_rate_at_5": 0.0, "hit_rate_at_10": 0.0}}
    hit = {"metrics": {"hit_rate_at_5": 1.0, "hit_rate_at_10": 1.0}}
    retrieval = {"dense": miss, "sparse": hit, "hybrid": miss, "hybrid_reranked": hit}
    grounded = {"correct": True, "grounded_correct": True}

    assert rb.classify_failure(item, retrieval, grounded) == "ok"
    assert rb.retrieval_warnings(retrieval) == ["dense_miss_at_10", "hybrid_miss_at_10"]
    both_miss = {**retrieval, "hybrid_reranked": miss}
    assert rb.classify_failure(item, both_miss, grounded) == "retrieval_failure"
