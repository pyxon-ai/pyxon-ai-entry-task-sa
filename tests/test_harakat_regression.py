"""Arabic diacritic (harakat) regression tests.

They cover the defects found by the harakat benchmark (src/pyxon_parser/harakat_benchmark.py)
and the invariants it checks: extraction fidelity per format, mark placement in PDF lines,
grapheme-safe chunks, deterministic query forms and display/copy text that keeps marks.
"""

import re
import shutil
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from pyxon_parser.analysis import ContentAnalyzer
from pyxon_parser.arabic import (
    ARABIC_MARKS,
    format_arabic_display,
    normalize_for_display,
    normalize_for_search,
)
from pyxon_parser.chunking import IntelligentChunker
from pyxon_parser.harakat_benchmark import (
    REFERENCE,
    TEST_DOCUMENTS,
    _comparable,
    _grapheme_issues,
    query_forms,
    reference_spans,
)
from pyxon_parser.models import ChunkStrategy
from pyxon_parser.ocr_eval import diacritic_scores, evaluate_transcription
from pyxon_parser.parsers import DocumentParser
from pyxon_parser.pdf_layout import Cluster, _group_lines, _line_text

MARK = re.compile(f"[{ARABIC_MARKS}]")
REFERENCE_TEXT = REFERENCE.read_text(encoding="utf-8")


def _cluster(text, x0, x1, baseline, seq, *, mark=False, space=False, size=14.0):
    return Cluster(
        text=text,
        x0=x0,
        x1=x1,
        baseline=baseline,
        top=baseline - 0.8 * size,
        bottom=baseline + 0.2 * size,
        size=size,
        bold=True,
        font="Calibri-Bold",
        seq=seq,
        is_mark=mark,
        is_space=space,
    )


# ------------------------------------------------------------------ PDF mark placement
def test_raised_zero_width_marks_and_spaces_stay_on_their_letters_line():
    """Word writes heading marks (and the spaces beside them) with their own origin up to
    ~10 pt above the letters. They used to form a letter-less line and were dropped."""
    # Visual order, left to right: ب (x 10-20) then ا (x 20-24): logical "اب".
    clusters = [
        _cluster("َ", 15, 15, 99.6, 0, mark=True),  # fatha over ب, raised 9.9 pt
        _cluster(" ", 14, 14, 103.2, 1, space=True),  # raised space glyph
        _cluster("ب", 10, 20, 109.5, 2),
        _cluster("ا", 20, 24, 109.5, 3),
    ]
    lines = _group_lines(clusters)

    assert len(lines) == 1
    text, rtl, _ = _line_text(lines[0], convention=None)
    assert rtl and text == "ابَ"


def test_marks_on_separate_physical_lines_are_not_merged():
    upper = [_cluster("ب", 10, 20, 100, 0), _cluster("ُ", 15, 15, 96, 1, mark=True)]
    lower = [_cluster("ت", 10, 20, 130, 2), _cluster("ِ", 15, 15, 134, 3, mark=True)]

    lines = _group_lines(upper + lower)

    assert [sorted(c.text for c in line) for line in lines] == [["ب", "ُ"], ["ت", "ِ"]]


def test_marks_never_attach_to_punctuation_next_to_a_letter():
    """A sukun drawn over the edge of a guillemet belongs to the adjacent letter."""
    clusters = [
        _cluster("«", 10, 14, 100, 0),
        _cluster("ْ", 14.2, 14.2, 100, 1, mark=True),
        _cluster("ت", 14, 22, 100, 2),
    ]
    text, _, _ = _line_text(clusters, convention=None)

    assert "تْ" in text
    assert "«ْ" not in text


# ------------------------------------------------------------------ extraction per format
def _extract(fmt):
    path = TEST_DOCUMENTS / f"ar_vocalized.{fmt}"
    return DocumentParser().parse(path.name, path.read_bytes()).text


@pytest.mark.parametrize("fmt", ["txt", "docx"])
def test_text_formats_preserve_every_mark_exactly(fmt):
    metrics = evaluate_transcription(_comparable(REFERENCE_TEXT), _comparable(_extract(fmt)))

    assert metrics["cer_with_diacritics"] == 0.0
    assert metrics["der"] == 0.0
    assert metrics["mark_f1"] == 1.0


@pytest.mark.skipif(shutil.which("antiword") is None, reason="antiword not installed")
def test_doc_preserves_every_mark_exactly():
    metrics = evaluate_transcription(_comparable(REFERENCE_TEXT), _comparable(_extract("doc")))

    assert metrics["cer_with_diacritics"] == 0.0 and metrics["der"] == 0.0


def test_word_generated_pdf_keeps_heading_and_body_marks():
    text = _extract("pdf")
    metrics = evaluate_transcription(_comparable(REFERENCE_TEXT), _comparable(text))

    # Before the line-grouping fix: DER 0.071, mark recall 0.893 (headings bare).
    assert metrics["der"] < 0.01
    assert metrics["mark_recall"] > 0.99
    assert metrics["detached_marks"] == 0
    for heading in ("الْفَصْلُ الْأَوَّلُ", "الْفَصْلُ الثَّانِي", "الْفَصْلُ الثَّالِثُ"):
        assert heading in normalize_for_display(text)


# ------------------------------------------------------------------ metrics
def test_diacritic_scores_split_omissions_additions_and_shifts():
    reference = "كَتَبَ"
    assert diacritic_scores(reference, reference)["mark_f1"] == 1.0
    missing = diacritic_scores(reference, "كَتَب")
    assert missing["mark_recall"] < 1.0 and missing["mark_precision"] == 1.0
    shifted = diacritic_scores("كَتْب", "كْتَب")  # each mark moved one letter
    assert shifted["misattached_marks"] == 2.0


# ------------------------------------------------------------------ chunks and queries
def test_small_chunks_are_grapheme_safe_verbatim_spans():
    document = DocumentParser().parse("ref.txt", REFERENCE_TEXT.encode())
    analysis = replace(ContentAnalyzer().analyze(document), strategy=ChunkStrategy.FIXED)
    chunker = IntelligentChunker(target_chars=200, overlap_chars=40, min_chars=60)
    chunks = chunker.chunk("doc", document, analysis)
    full = normalize_for_display(document.text)

    assert len(chunks) > 3
    for chunk in chunks:
        assert _grapheme_issues(normalize_for_display(chunk.text), full) == []
    covered = " ".join(chunk.text for chunk in chunks)
    assert _marks(covered) >= _marks(document.text)


def _marks(text):
    return Counter(MARK.findall(normalize_for_display(text)))


def test_query_forms_are_deterministic_and_share_one_search_form():
    span = "كَيْفَ تَمَكَّنَ الْأَرْنَبُ مِنَ النَّجَاةِ"
    forms = query_forms(span)

    assert forms["full"] == normalize_for_display(span)
    assert set(MARK.findall(forms["partial"])) == {"ّ"}
    assert not MARK.search(forms["none"])
    assert len({normalize_for_search(f) for f in forms.values()}) == 1
    assert reference_spans(REFERENCE_TEXT)  # spans are cut from the source, not generated


def test_display_and_copy_text_keep_marks_and_only_display_modes_hide_them():
    text = "قَالَتْ: «الْعِلْمُ نُورٌ»"
    source = format_arabic_display(text, "source")

    assert _marks(source) == _marks(text)
    assert not MARK.search(format_arabic_display(text, "none"))
    assert set(MARK.findall(format_arabic_display(text, "partial"))) <= {"ّ"}


def test_reference_file_is_the_generated_documents_source():
    assert Path(REFERENCE).exists()
    assert len(MARK.findall(normalize_for_display(REFERENCE_TEXT))) == 343


def test_truncation_never_separates_a_letter_from_its_marks():
    from pyxon_parser.arabic import truncate_graphemes

    text = normalize_for_display(REFERENCE_TEXT.replace("\n", " "))
    for limit in range(5, 200):
        cut = truncate_graphemes(text, limit)
        assert len(cut) <= limit
        assert text.startswith(cut)
        rest = text[len(cut) :]
        assert not (rest and MARK.match(rest[0])), limit  # no mark left behind
    assert truncate_graphemes("قصير", 10) == "قصير"
    assert truncate_graphemes("الْعِلْمُ نُورٌ يُضِيءُ", 12, ellipsis="…").endswith("…")
