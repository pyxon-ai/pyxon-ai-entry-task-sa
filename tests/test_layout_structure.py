"""Unit tests for glyph-level reconstruction, structure classification,
OCR metrics and provenance. Synthetic glyph clusters reproduce the encoding
of the affected PDFs (visual order, no space glyphs, zero-width harakat
emitted before their base, ligatures with logically ordered ToUnicode)."""

import os
from pathlib import Path

import pytest

from pyxon_parser.chunking import IntelligentChunker
from pyxon_parser.models import ChunkStrategy, DocumentAnalysis, ParsedDocument, TextBlock
from pyxon_parser.ocr_eval import evaluate_transcription
from pyxon_parser.parsers import attach_page_spans
from pyxon_parser.pdf_layout import (
    Cluster,
    LayoutBlock,
    Line,
    _constrain_lam_ligature,
    _line_text,
    brackets_shape_encoded,
    mark_stream_convention,
    visual_to_logical,
)
from pyxon_parser.provenance import letter_overlap, validate_provenance
from pyxon_parser.structure import classify_document

SIZE = 13.0


def _glyphs(spec):
    """spec: list of (text, x0, width); marks have width 0. Stream order = list order."""
    clusters = []
    for seq, (text, x0, width) in enumerate(spec):
        mark = width == 0
        clusters.append(
            Cluster(text, x0, x0 + width, 100.0, 88.0, 104.0, SIZE, False, "F", seq, mark, False)
        )
    return clusters


def test_visual_stream_without_spaces_is_rebuilt_in_logical_order():
    # Logical "كَبِير مِن": visual left-to-right is ن م | ير ب ك. The ligature
    # "ير" keeps its (already logical) internal order; marks precede their base.
    clusters = _glyphs(
        [
            ("ن", 10.0, 5.0),
            ("ِ", 17.0, 0),
            ("م", 15.0, 5.0),
            ("ير", 26.0, 7.0),
            ("ِ", 34.0, 0),
            ("ب", 33.0, 3.0),
            ("َ", 38.0, 0),
            ("ك", 36.0, 5.0),
        ]
    )
    text, rtl, _ = _line_text(clusters, convention=1)
    assert rtl
    assert text == "كَبِير مِن"


def test_mark_stream_convention_is_learned_from_unambiguous_marks():
    spec = []
    x = 0.0
    for _ in range(40):
        spec += [("َ", x + 2.0, 0), ("ب", x, 4.0)]
        x += 4.0
    assert mark_stream_convention([_glyphs(spec)], min_votes=10) == 1


def test_lam_alef_ligature_marks_follow_orthography():
    cluster = Cluster("لأ", 0, 8, 100, 88, 104, SIZE, False, "F", 0, False, False)
    cluster.marks = [[], ["َ", "ُ"]]  # both vowels landed on the hamza seat
    _constrain_lam_ligature(cluster)
    assert cluster.marks == [["َ"], ["ُ"]]  # لَأُ

    plain = Cluster("لا", 0, 8, 100, 88, 104, SIZE, False, "F", 0, False, False)
    plain.marks = [[], ["َ"]]  # a bare alef cannot carry fatha
    _constrain_lam_ligature(plain)
    assert plain.marks == [["َ"], []]  # لَا


def test_numbers_keep_left_to_right_order_inside_rtl_line():
    # visual: R R EN EN R  -> logical: last R first, digits keep their order
    order = visual_to_logical(["R", "R", "EN", "EN", "R"], rtl=True)
    assert order == [4, 2, 3, 1, 0]


def test_shape_encoded_brackets_are_detected():
    lines = [Line(")١( نص", 0, 0, 1, 1, SIZE, 0, True, ("F",)) for _ in range(4)]
    assert brackets_shape_encoded(lines)
    assert not brackets_shape_encoded([Line("(١) نص", 0, 0, 1, 1, SIZE, 0, True, ("F",))] * 4)


def _block(text, y0, size=12.0, bold=0.0, lines=1, width=400.0):
    line = Line(text, 50, y0, 50 + width, y0 + size, size, bold, True, ("F",))
    return LayoutBlock(
        text, [line] * lines, (50, y0, 50 + width, y0 + size * lines), size, bold, False, False
    )


def test_publisher_address_is_metadata_not_a_section_heading():
    prose = "نص " * 120
    pages = [
        [_block("غزلان الغابة", 300, size=24)],
        [_block("كامل كيلاني", 300, size=16)],
        [_block("يوركهاوس، شييتستريت، وندسور، SL4 1DD، المملكة المتحدة", 700, size=9)],
        [_block("الفصل الأول", 100, size=20), _block(prose, 200, lines=8), _block("١١", 790)],
        [_block("الفصل الأول", 40, size=10), _block(prose, 100, lines=8), _block("١٢", 790)],
        [_block("(1) الأختان", 80, bold=1.0), _block(prose, 120, lines=8), _block("١٣", 790)],
    ]
    result = classify_document(pages, [842.0] * len(pages))
    kinds = {item.block.text: item.kind for page in result for item in page}
    assert kinds["يوركهاوس، شييتستريت، وندسور، SL4 1DD، المملكة المتحدة"] == "publisher_metadata"
    assert kinds["غزلان الغابة"] == "cover"
    assert result[3][0].kind == "chapter_heading"
    assert result[4][0].kind == "header"  # running header repeats the chapter title
    assert kinds["(1) الأختان"] == "section_heading"
    assert {result[3][2].kind, result[4][2].kind} == {"page_number"}


def test_ocr_metrics_separate_letters_diacritics_and_boundaries():
    reference = "تَنْجُو مِنْ أَخْطارِ الْغابَةِ"
    merged = "تَنْجُومِنْ أَخْطارِالْغابَةِ"
    report = evaluate_transcription(reference, merged)
    assert report["cer_without_diacritics"] > 0
    assert report["word_boundary_recall"] < 1.0
    assert report["der"] == 0.0

    undotted = evaluate_transcription(reference, "تنجو من أخطار الغابة")
    assert undotted["cer_without_diacritics"] == 0.0
    assert undotted["mark_recall"] == 0.0
    assert undotted["word_boundary_precision"] == 1.0

    perfect = evaluate_transcription(reference, reference)
    assert perfect["cer_with_diacritics"] == 0.0 and perfect["der"] == 0.0


def test_chunk_spans_point_into_stored_page_text():
    blocks = [
        TextBlock("الفصل الأول", page=3, kind="chapter_heading", order=0),
        TextBlock("نص الفقرة الأولى. " * 30, page=3, kind="body_paragraph", order=1),
        TextBlock("١٣", page=3, kind="page_number", order=2),
        TextBlock("تكملة الفقرة على الصفحة التالية. " * 30, page=4, kind="body_paragraph", order=3),
    ]
    metadata: dict = {}
    blocks = attach_page_spans(blocks, metadata)
    document = ParsedDocument("x.pdf", "application/pdf", blocks, "sha")
    analysis = DocumentAnalysis(ChunkStrategy.DYNAMIC, "ar", (), 4, 1, 0.0, ())
    chunks = IntelligentChunker(target_chars=500, overlap_chars=60).chunk("d", document, analysis)
    page_texts = {page: "\n".join(b.text for b in blocks if b.page == page) for page in (3, 4)}
    report = validate_provenance(chunks, page_texts, {3, 4})
    assert report["valid"], report
    assert all("١٣" not in chunk.text for chunk in chunks)  # page numbers are not content
    assert {chunk.section for chunk in chunks} == {"الفصل الأول"}
    assert chunks[-1].page_end == 4


def test_letter_overlap_is_order_independent():
    assert letter_overlap("كبير", "ريبك") == 1.0
    assert letter_overlap("كبير", "صغير") < 0.6


BOOKS = Path(os.getenv("PYXON_ARABIC_BOOKS", ""))


@pytest.mark.skipif(
    not (BOOKS.is_dir() and (BOOKS / "gazelles.pdf").exists()),
    reason="set PYXON_ARABIC_BOOKS to a folder with the Hindawi test PDFs",
)
def test_reported_corruptions_are_repaired_in_real_books():
    import re

    from pyxon_parser.arabic import strip_diacritics
    from pyxon_parser.extraction import AdaptivePageExtractor
    from pyxon_parser.parsers import DocumentParser

    parser = DocumentParser(AdaptivePageExtractor(None, mode="native"))
    text = " ".join(
        parser.parse(f"{name}.pdf", (BOOKS / f"{name}.pdf").read_bytes()).text
        for name in ("gazelles", "king", "stable", "rabbit")
        if (BOOKS / f"{name}.pdf").exists()
    )
    plain = re.sub(r"\s+", " ", strip_diacritics(text))
    for expected in ("الفصل الثاني", "تنجو من أخطار الغابة", "أبو زياد", "المسكين", "ساعتين"):
        assert re.search(rf"(?<!\S){expected}(?![^\s.,،؛:!؟»)])", plain), expected
    for corrupted in ("الفصلالثاني", "تنجومن", "أبوزياد", "المسكني", "ساعتني"):
        assert corrupted not in plain
