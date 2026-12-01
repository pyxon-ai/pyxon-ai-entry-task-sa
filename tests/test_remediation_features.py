"""Tests for the post-audit remediation: search, storage lifecycle, parsing and layout."""

import io
import sqlite3

import fitz
import numpy as np
import pytest
from docx import Document

from pyxon_parser.analysis import ContentAnalyzer
from pyxon_parser.arabic import clitic_variants, expand_clitics, normalize_for_search
from pyxon_parser.benchmark import RssPeak, process_rss_mb
from pyxon_parser.chunking import IntelligentChunker
from pyxon_parser.parsers import DocumentParser
from pyxon_parser.pdf_layout import Cluster, LayoutBlock, Line, _repair_swapped_lam_alef
from pyxon_parser.pipeline import DocumentPipeline
from pyxon_parser.scale_benchmark import chunk_coherence
from pyxon_parser.storage import SQLStore
from pyxon_parser.structure import FRONT_MATTER_KINDS, MARGINAL_KINDS, classify_document


class FakeEmbedder:
    dimension = 3

    def documents(self, texts):
        return np.asarray([[1.0, 0.0, 0.0] for _ in texts], dtype=np.float32)

    def query(self, text):
        return np.asarray([1.0, 0.0, 0.0], dtype=np.float32)


class RecordingVectors:
    def __init__(self):
        self.ids: list[str] = []
        self.deleted: list[str] = []

    def delete_document(self, document_id):
        self.deleted.append(document_id)

    def upsert(self, chunks, vectors):
        self.ids = [chunk.id for chunk in chunks]

    def search(self, vector, limit=10, document_id=None):
        return [(chunk_id, 1.0) for chunk_id in self.ids[:limit]]


def _pipeline(tmp_path, vectors=None):
    return DocumentPipeline(
        embedder=FakeEmbedder(),
        sql=SQLStore(tmp_path / "features.db"),
        vectors=vectors or RecordingVectors(),
    )


# ------------------------------------------------------------- Arabic clitics
@pytest.mark.parametrize(
    ("token", "expected"),
    [
        ("والمحطه", ("المحطه",)),
        ("فالقرار", ("القرار",)),
        ("بالكتاب", ("الكتاب",)),
        ("كالكتاب", ("الكتاب",)),
        ("للكتاب", ("الكتاب",)),
        ("وبالكتاب", ("بالكتاب", "الكتاب")),
    ],
)
def test_clitic_variants_strip_attached_proclitics(token, expected):
    assert clitic_variants(token) == expected


@pytest.mark.parametrize("token", ["وجد", "ورقه", "فقال", "كتاب", "retrieval"])
def test_short_or_non_clitic_words_are_not_split(token):
    assert clitic_variants(token) == ()


def test_expand_clitics_only_appends_variants():
    assert expand_clitics("والمحطه تعمل") == "والمحطه تعمل المحطه"
    assert expand_clitics("نص عادي") == "نص عادي"


def test_sparse_search_matches_with_and_without_clitics(tmp_path):
    pipeline = _pipeline(tmp_path)
    station = pipeline.ingest("station.txt", "تعمل والمحطة بالطاقة الشمسية طوال اليوم.".encode())
    library = pipeline.ingest("library.txt", "أعار أمين المكتبة الكتاب للطالب المجتهد.".encode())

    def documents_hit(query):
        hits = pipeline.sql.sparse_search(normalize_for_search(query))
        rows = pipeline.sql.chunks_by_ids([cid for cid, _ in hits])
        return {row["document_id"] for row in rows.values()}

    # text has the clitic ("والمحطة"), query is bare
    assert documents_hit("المحطة") == {station.document_id}
    # query has the clitic ("بالكتاب"), text is bare ("الكتاب")
    assert documents_hit("بالكتاب") == {library.document_id}


def test_old_fts_index_is_rebuilt_once_on_open(tmp_path):
    path = tmp_path / "features.db"
    pipeline = _pipeline(tmp_path)
    pipeline.ingest("station.txt", "تعمل والمحطة بالطاقة الشمسية.".encode())
    with sqlite3.connect(path) as db:  # simulate a database written before FTS v1
        db.execute("DELETE FROM chunks_fts")
        db.execute(
            "INSERT INTO chunks_fts(chunk_id, normalized_text) "
            "SELECT id, normalized_text FROM chunks"
        )
        db.execute("PRAGMA user_version = 0")
    reopened = SQLStore(path)
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == SQLStore.FTS_VERSION
    assert reopened.sparse_search(normalize_for_search("المحطة"))


# ----------------------------------------------------------- storage lifecycle
def test_delete_document_removes_vectors_then_sql(tmp_path):
    vectors = RecordingVectors()
    pipeline = _pipeline(tmp_path, vectors)
    result = pipeline.ingest("note.txt", "ملاحظة قصيرة عن الري بالتنقيط في المزارع.".encode())
    assert pipeline.delete_document(result.document_id) is True
    assert vectors.deleted[-1] == result.document_id
    assert pipeline.sql.document_record(result.document_id) is None
    assert pipeline.sql.document_chunks(result.document_id) == []
    assert not pipeline.sql.sparse_search(normalize_for_search("التنقيط"))
    assert pipeline.delete_document(result.document_id) is False


def test_delete_keeps_sql_when_vector_delete_fails(tmp_path):
    class FailingVectors(RecordingVectors):
        def delete_document(self, document_id):
            raise RuntimeError("vector store unreachable")

    vectors = FailingVectors()
    pipeline = _pipeline(tmp_path, vectors)
    # Ingest deletes vectors first too, so swap the failing store in afterwards.
    pipeline.vectors = RecordingVectors()
    result = pipeline.ingest("note.txt", "نص للتجربة عن الطاقة.".encode())
    pipeline.vectors = vectors
    with pytest.raises(RuntimeError):
        pipeline.delete_document(result.document_id)
    assert pipeline.sql.document_record(result.document_id) is not None


def test_reupload_under_new_name_keeps_previous_names(tmp_path):
    pipeline = _pipeline(tmp_path)
    content = "نفس المحتوى بالضبط تحت اسمين مختلفين.".encode()
    pipeline.ingest("first.txt", content)
    second = pipeline.ingest("second.txt", content)
    record = pipeline.sql.document_record(second.document_id)
    assert record["name"] == "second.txt"
    assert record["document_metadata"]["previous_names"] == ["first.txt"]
    assert pipeline.sql.document_count() == 1


# --------------------------------------------------------------------- parsing
def test_docx_tables_stay_in_document_order():
    document = Document()
    document.add_heading("Pricing", level=1)
    document.add_paragraph("The table below lists the plans.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Plan", "Price"
    table.cell(1, 0).text, table.cell(1, 1).text = "Basic", "10"
    document.add_paragraph("Prices exclude VAT.")
    buffer = io.BytesIO()
    document.save(buffer)
    parsed = DocumentParser().parse("pricing.docx", buffer.getvalue())
    assert [block.kind for block in parsed.blocks] == ["heading", "paragraph", "table", "paragraph"]
    assert parsed.blocks[2].text == "Plan | Price\nBasic | 10"


def _pdf_bytes(pages: int = 6) -> bytes:
    document = fitz.open()
    for number in range(pages):
        page = document.new_page()
        page.insert_text((72, 72), f"Page {number + 1} " + "content " * 40, fontsize=11)
    data = document.tobytes()
    document.close()
    return data


def test_intact_pdf_has_no_damage_warning():
    _, metadata = DocumentParser.native_pdf_pages(_pdf_bytes())
    assert metadata["repaired_damaged_file"] is False
    assert metadata["warnings"] == ()


def test_truncated_pdf_is_flagged_as_repaired():
    data = _pdf_bytes()
    _, metadata = DocumentParser.native_pdf_pages(data[: int(len(data) * 0.8)])
    assert metadata["repaired_damaged_file"] is True
    assert metadata["warnings"] and "تالف" in metadata["warnings"][0]
    assert metadata["diagnostics"]["warning"] == metadata["warnings"]


# ---------------------------------------------------------------- glyph layout
def _cluster(text, x0, width, baseline=100.0, mark=False):
    return Cluster(
        text,
        x0,
        x0 + width,
        baseline,
        baseline - 12,
        baseline + 4,
        13.0,
        False,
        "F",
        0,
        mark,
        False,
    )


def test_swapped_lam_alef_labels_are_repaired():
    lam = _cluster("لْ", 10.0, 8.0)
    alef = _cluster("أ", 14.0, 0.0, baseline=90.0)  # zero-width "letter" above the lam
    clusters = [lam, alef]
    assert _repair_swapped_lam_alef(clusters) == 1
    assert (lam.text, alef.text, alef.is_mark) == ("لأ", "ْ", True)


@pytest.mark.parametrize(
    "alef",
    [
        _cluster("أ", 14.0, 4.0),  # a real, visible alef glyph
        _cluster("أ", 40.0, 0.0),  # zero width but outside the lam glyph
        _cluster("أ", 14.0, 0.0, baseline=60.0),  # on another line
    ],
)
def test_genuine_alef_glyphs_are_left_alone(alef):
    lam = _cluster("لْ", 10.0, 8.0)
    assert _repair_swapped_lam_alef([lam, alef]) == 0
    assert lam.text == "لْ"


# ------------------------------------------------------------------- structure
def _block(text, y0, size=12.0, lines=1, x0=50.0, width=400.0):
    line = Line(text, x0, y0, x0 + width, y0 + size, size, 0.0, True, ("F",))
    return LayoutBlock(
        text, [line] * lines, (x0, y0, x0 + width, y0 + size * lines), size, 0.0, False, False
    )


def test_document_starting_with_content_has_no_front_matter():
    prose = "هذا نص عربي طويل يشرح الفكرة الأساسية للفصل بالتفصيل. " * 6
    pages = [
        [
            _block("الفصل الأول: رحلة النهر", 80, size=18),
            _block(prose, 140, lines=5),
            _block(prose, 260, lines=5),
        ],
        [_block(prose, 80, lines=5), _block(prose, 200, lines=5)],
        [_block("الفصل الثاني: العودة", 80, size=18), _block(prose, 140, lines=5)],
    ]
    result = classify_document(pages, [842.0] * 3)
    kinds = [item.kind for page in result for item in page]
    assert not FRONT_MATTER_KINDS.intersection(kinds)


def test_slide_deck_titles_are_content_not_front_matter():
    titles = [f"Slide topic number {n}" for n in range(1, 9)]
    pages = [[_block("Lecture 7: Neural Networks", 200, size=28, width=700)]]
    for title in titles[1:]:
        pages.append(
            [
                _block(title, 40, size=24, width=700),
                _block("A bullet point that explains this topic in a sentence.", 120, width=700),
                _block("Another bullet with a second idea about the topic.", 160, width=700),
                _block("CS 101 · Lecture 7", 510, size=9, width=200),
            ]
        )
    result = classify_document(pages, [540.0] * len(pages), page_widths=[960.0] * len(pages))
    for page in result[1:]:
        kinds = {item.block.text: item.kind for item in page}
        title = next(text for text in kinds if text.startswith("Slide topic"))
        assert kinds[title] not in FRONT_MATTER_KINDS | MARGINAL_KINDS
        assert kinds["CS 101 · Lecture 7"] in MARGINAL_KINDS


# --------------------------------------------------------------------- analysis
@pytest.mark.parametrize(
    "text",
    [
        "Introduction",
        "RESULTS AND DISCUSSION",
        "Methods for Arabic Retrieval",
        "المقدمة",
        "الفصلُ الأولُ",
    ],
)
def test_headings_are_recognised(text):
    assert ContentAnalyzer()._is_heading(text, "paragraph")


@pytest.mark.parametrize(
    "text",
    [
        "This sentence ends with a period.",
        "Plan | Price",
        "A Very Long Title " * 8,
        "First line\nSecond line",
    ],
)
def test_prose_is_not_a_heading(text):
    assert not ContentAnalyzer()._is_heading(text, "paragraph")


# --------------------------------------------------------------------- chunking
def test_chunk_size_comes_from_environment(monkeypatch):
    monkeypatch.setenv("CHUNK_TARGET_CHARS", "900")
    monkeypatch.setenv("CHUNK_OVERLAP_CHARS", "100")
    monkeypatch.setenv("CHUNK_MIN_CHARS", "200")
    chunker = IntelligentChunker.from_environment()
    assert (chunker.target_chars, chunker.overlap_chars, chunker.min_chars) == (900, 100, 200)


def test_chunk_defaults_and_invalid_environment(monkeypatch):
    for name in ("CHUNK_TARGET_CHARS", "CHUNK_OVERLAP_CHARS", "CHUNK_MIN_CHARS"):
        monkeypatch.delenv(name, raising=False)
    chunker = IntelligentChunker.from_environment()
    assert (chunker.target_chars, chunker.overlap_chars, chunker.min_chars) == (1400, 180, 360)
    monkeypatch.setenv("CHUNK_OVERLAP_CHARS", "5000")
    with pytest.raises(ValueError):
        IntelligentChunker.from_environment()


# ------------------------------------------------------------------- benchmarks
def test_process_rss_is_reported_in_megabytes():
    pytest.importorskip("psutil")
    rss = process_rss_mb()
    assert rss is not None and rss > 10  # a Python process with numpy loaded
    with RssPeak() as peak:
        _ = bytearray(8 * 1024 * 1024)
    assert peak.peak_mb is not None and peak.peak_mb >= rss * 0.5


def test_chunk_coherence_statistics():
    stats = chunk_coherence(["قصير.", "نص متوسط الطول ينتهي بنقطة." * 10, "x" * 900], min_chars=100)
    assert stats["chunks"] == 3
    assert stats["fragment_ratio"] == pytest.approx(1 / 3, abs=0.001)
    assert 0.0 <= stats["boundary_score"] <= 1.0
    assert chunk_coherence([], 100) == {"chunks": 0}
