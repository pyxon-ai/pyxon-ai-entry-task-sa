import fitz
import numpy as np

from pyxon_parser.benchmark import BenchmarkCase, compare_retrieval_strategies, run_benchmark
from pyxon_parser.models import GeneratedAnswer, RetrievalResult
from pyxon_parser.pipeline import DocumentPipeline
from pyxon_parser.storage import SQLStore


class FakeEmbedder:
    dimension = 3

    def documents(self, texts):
        return np.asarray([[1.0, 0.0, 0.0] for _ in texts], dtype=np.float32)

    def query(self, text):
        return np.asarray([1.0, 0.0, 0.0], dtype=np.float32)


class FakeVectors:
    def __init__(self):
        self.ids = []

    def upsert(self, chunks, vectors):
        assert len(chunks) == len(vectors)
        self.ids = [chunk.id for chunk in chunks]

    def search(self, vector, limit=10, document_id=None):
        assert vector.tolist() == [1.0, 0.0, 0.0]
        return [(chunk_id, 1.0 - index * 0.1) for index, chunk_id in enumerate(self.ids[:limit])]


def test_pipeline_rejects_citation_that_does_not_resolve_to_source(tmp_path):
    pipeline = DocumentPipeline(
        embedder=FakeEmbedder(), sql=SQLStore(tmp_path / "citations.db"), vectors=FakeVectors()
    )
    result = pipeline.ingest("source.txt", "نص أصلي موثق عن المشروع.".encode())
    retrieval = RetrievalResult(
        "bad",
        result.document_id,
        "نص غير موجود في المصدر",
        1.0,
        metadata={"source_spans": [{"page": None, "start": 0, "end": 10}]},
    )

    answer = pipeline._validate_answer_citations(
        GeneratedAnswer("إجابة غير موثقة", (1,), "test"), [retrieval]
    )

    assert not answer.answerable
    assert not answer.citations
    assert answer.diagnostics["citation_validation"]["rejected"]


def test_pipeline_persists_and_hybrid_retrieves_arabic(tmp_path):
    sql = SQLStore(tmp_path / "test.db")
    pipeline = DocumentPipeline(embedder=FakeEmbedder(), sql=sql, vectors=FakeVectors())
    text = (
        "الرِّياضُ هي عاصِمَةُ المملكة العربية السعودية.\n\nيُحافِظُ النظام على التَّشكيلِ والنص الأصلي."
    ).encode()

    first = pipeline.ingest("arabic.txt", text)
    second = pipeline.ingest("arabic.txt", text)
    results = pipeline.search("أين تقع الرياض؟", limit=3)

    assert first.document_id == second.document_id
    assert sql.document_count() == 1
    assert len(sql.all_chunk_texts()) == first.chunks_created
    assert results[0].document_id == first.document_id
    assert "الرِّياضُ" in results[0].text
    assert results[0].dense_rank == 1
    assert results[0].sparse_rank == 1


def test_benchmark_runs_against_injected_pipeline(tmp_path):
    pipeline = DocumentPipeline(
        embedder=FakeEmbedder(),
        sql=SQLStore(tmp_path / "benchmark.db"),
        vectors=FakeVectors(),
    )
    pipeline.ingest("sample.txt", b"Qdrant stores vector embeddings.")
    cases = (BenchmarkCase("vector database", ("qdrant",), "en"),)

    report = run_benchmark(pipeline, cases=cases, k=1)

    assert report["aggregate"]["recall_at_k"] == 1.0
    assert report["aggregate"]["mrr"] == 1.0
    assert report["aggregate"]["documents"] == 1

    comparison = compare_retrieval_strategies(pipeline, cases=cases, k_values=(1, 3))
    assert set(comparison) == {"dense", "sparse", "hybrid", "hybrid_reranked"}
    assert comparison["hybrid"]["aggregate"]["recall_at_1"] == 1.0


def test_pipeline_routes_document_metadata_without_vector_search(tmp_path):
    pipeline = DocumentPipeline(
        embedder=FakeEmbedder(),
        sql=SQLStore(tmp_path / "metadata.db"),
        vectors=FakeVectors(),
    )
    result = pipeline.ingest(
        "story.txt", "الفصل الأول من قصة أدبية. قال البطل لصديقه مرحبًا.".encode()
    )

    answer, sources, intent = pipeline.respond("ما نوع المستند؟", document_id=result.document_id)

    assert intent.value == "document_metadata"
    assert "قصة أدبية" in answer.text
    assert sources == []

    comparison, _, comparison_intent = pipeline.respond(
        "قارن بين البطل وصديقه", document_id=result.document_id
    )
    assert comparison_intent.value == "comparison"
    assert comparison.status.value == "evidence_found_synthesis_required"


def test_sql_persists_page_representations_and_original_source(tmp_path):
    sql = SQLStore(tmp_path / "pages.db")
    pipeline = DocumentPipeline(embedder=FakeEmbedder(), sql=sql, vectors=FakeVectors())
    source = "نَصٌّ عربيٌّ محفوظ بالتشكيل.".encode()

    result = pipeline.ingest("sample.txt", source)
    record = sql.document_record(result.document_id)

    assert sql.source_content(result.document_id) == source
    assert record is not None


def test_pdf_page_inspector_data_is_persisted(tmp_path):
    document = fitz.open()
    document.new_page().insert_text((72, 100), "Physical page one")
    document.new_page()
    source = document.tobytes()
    document.close()
    sql = SQLStore(tmp_path / "pdf-pages.db")
    pipeline = DocumentPipeline(embedder=FakeEmbedder(), sql=sql, vectors=FakeVectors())

    result = pipeline.ingest("sample.pdf", source)
    pages = sql.document_pages(result.document_id)

    assert [page["page_number"] for page in pages] == [1, 2]
    assert pages[0]["display_text"] == "Physical page one"
    assert pages[0]["raw_native_text"].strip() == "Physical page one"
    assert pages[0]["reconstructed_native_text"] == "Physical page one"
    assert pages[0]["validated_display_text"] == "Physical page one"
    assert pages[0]["extraction_engine"] == "native-glyph-layout"
    assert result.processing_diagnostics["provenance_validation"]["valid"]
    assert pages[1]["display_text"] == ""
    assert sql.source_content(result.document_id) == source


def test_relationship_query_returns_grounded_local_answer(tmp_path):
    pipeline = DocumentPipeline(
        embedder=FakeEmbedder(),
        sql=SQLStore(tmp_path / "relationship.db"),
        vectors=FakeVectors(),
    )
    result = pipeline.ingest(
        "story.txt",
        "ولد ميكائيل في موسكو ثم عاد إليها بعد رحلته. الفصل الثاني يدور في منزله بموسكو.".encode(),
    )

    answer, results, intent = pipeline.respond(
        "ما علاقة موسكو بأحداث القصة؟", document_id=result.document_id
    )

    assert intent.value == "relationship_qa"
    assert answer.status.value == "answer_found"
    assert answer.answerable
    assert "موسكو" in answer.text
    assert answer.citations
    assert answer.diagnostics["normalized_query"]
    assert results[0].metadata["fusion_score"] > 0
