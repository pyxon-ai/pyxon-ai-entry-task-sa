import fitz

from pyxon_parser.benchmark import evaluate_extraction_pair
from pyxon_parser.chunking import IntelligentChunker
from pyxon_parser.extraction import (
    NATIVE_ENGINE,
    AdaptivePageExtractor,
    ExtractionCandidate,
    TextQualityGate,
)
from pyxon_parser.models import ChunkStrategy, DocumentAnalysis, ParsedDocument, TextBlock
from pyxon_parser.parsers import DocumentParser
from pyxon_parser.pipeline import DocumentPipeline


class FakeOCR:
    name = "fake-arabic-ocr"

    def __init__(self, text: str) -> None:
        self.text = text
        self.calls = 0

    def extract(self, image, *, page_number, dpi):
        self.calls += 1
        return ExtractionCandidate(
            self.name,
            self.text,
            12.0,
            {"page_number": page_number, "dpi": dpi},
        )


def _pdf(text: str) -> bytes:
    document = fitz.open()
    document.new_page().insert_text((72, 120), text)
    content = document.tobytes()
    document.close()
    return content


def test_adaptive_extraction_uses_ocr_for_unreliable_native_text():
    expected = "هٰذَا نَصٌّ عَرَبِيٌّ مُشَكَّلٌ وَمُكْتَمِلٌ لِاخْتِبَارِ الاِسْتِخْرَاجِ التَّكَيُّفِيِّ."
    provider = FakeOCR(expected)
    parser = DocumentParser(AdaptivePageExtractor(provider, dpi=300))

    parsed = parser.parse("broken.pdf", _pdf("x"))
    page = parsed.metadata["page_extractions"][1]

    assert provider.calls == 1
    assert page["extraction_engine"] == provider.name
    assert page["raw_native_text"].strip() == "x"
    assert page["raw_ocr_text"] == expected
    assert "َ" in page["selected_display_text"]
    assert "َ" not in page["normalized_retrieval_text"]


def test_clean_native_page_does_not_run_optional_ocr():
    provider = FakeOCR("يجب ألا يُستخدم هذا النص")
    parser = DocumentParser(AdaptivePageExtractor(provider))
    clean = "This is a complete native text page with reliable words and ordinary whitespace."

    parsed = parser.parse("clean.pdf", _pdf(clean))

    assert provider.calls == 0
    record = parsed.metadata["page_extractions"][1]
    assert record["extraction_engine"] == NATIVE_ENGINE
    assert record["selection_reason"]
    assert not record["unresolved"]


def test_quality_gate_reports_signals_not_accuracy_claims():
    signals, warnings = TextQualityGate().assess("ك ل م ا ت ك ل م ا ت ك ل م ا ت")

    assert "routing_quality_score" in signals
    assert signals["single_letter_token_ratio"] == 1.0
    assert warnings
    assert "ocr_accuracy" not in signals


def test_quality_gate_flags_valid_unicode_with_broken_arabic_order():
    gate = TextQualityGate()
    # Shapes of the legacy corruption: marks displaced to the next word and
    # two vowels on one letter. All characters are valid Unicode.
    corrupted = "قدّر َفي الغابةِ أَنأَمِريَته َّكانت ًتنجومنْأَخطارِالغابةِ والمسكِنيُ لأَُكَدِّرَنَّ"
    clean = "قَدَّرَ في الْغابَةِ أَنَّ أَمِيرَتَهُ كانَتْ تَنْجُو مِنْ أَخْطارِ الْغابَةِ والْمِسْكِينُ"
    bad, _ = gate.assess(corrupted)
    good, _ = gate.assess(clean)
    assert not gate.reliable(bad)
    assert gate.reliable(good)
    assert bad["word_initial_mark_ratio"] > 0
    assert bad["orthographic_violation_ratio"] > 0


def test_hamzat_wasl_vowel_is_not_an_orthographic_violation():
    signals, _ = TextQualityGate().assess("اُدْنُ مِنْ الاِسْتِخْراجِ وَاِسْمِهِ")
    assert signals["orthographic_violation_ratio"] == 0.0


def test_ocr_mode_forces_ocr_on_born_digital_pdf():
    expected = "هذا نص عربي واضح يكفي لاجتياز بوابة الجودة في وضع التعرف الضوئي."
    provider = FakeOCR(expected)
    clean = "This is a complete native text page with reliable words and ordinary whitespace."
    parser = DocumentParser(AdaptivePageExtractor(provider, dpi=200, mode="ocr"))

    parsed = parser.parse("clean.pdf", _pdf(clean))
    record = parsed.metadata["page_extractions"][1]

    assert provider.calls == 1
    assert record["extraction_engine"] == provider.name
    assert record["reconstructed_native_text"].startswith("This is a complete")
    assert record["candidates"][NATIVE_ENGINE]["text"].startswith("This is")
    assert parsed.metadata["ocr_processed_pages"] == (1,)


def test_native_mode_never_runs_ocr_and_compare_keeps_all_candidates():
    provider = FakeOCR("نص")
    parser = DocumentParser(AdaptivePageExtractor(provider, mode="native"))
    parser.parse("broken.pdf", _pdf("x"))
    assert provider.calls == 0

    second = FakeOCR("هذا نص عربي واضح يكفي لاجتياز بوابة الجودة في وضع المقارنة.")
    second.name = "second-ocr"
    clean = "This is a complete native text page with reliable words and ordinary whitespace."
    parser = DocumentParser(
        AdaptivePageExtractor(provider, mode="compare", compare_providers=(second,))
    )
    record = parser.parse("clean.pdf", _pdf(clean)).metadata["page_extractions"][1]
    assert set(record["candidates"]) == {NATIVE_ENGINE, provider.name, second.name}
    assert record["extraction_engine"] == NATIVE_ENGINE


def test_failing_ocr_engine_falls_back_with_recorded_reason():
    class Broken:
        name = "broken-ocr"

        def extract(self, image, *, page_number, dpi):
            raise RuntimeError("model weights missing")

    parser = DocumentParser(AdaptivePageExtractor(Broken(), mode="ocr"))
    record = parser.parse("x.pdf", _pdf("Native text that stays selected after failure."))
    page = record.metadata["page_extractions"][1]
    assert page["extraction_engine"] == NATIVE_ENGINE
    assert "model weights missing" in page["fallback_reason"]
    assert "error" in page["candidates"]["broken-ocr"]


def test_chunk_page_coverage_uses_all_contributing_pages():
    document = ParsedDocument(
        "multi-page.txt",
        "text/plain",
        [TextBlock(("word " * 20).strip(), page=page) for page in (1, 2, 3)],
        "sha",
    )
    analysis = DocumentAnalysis(ChunkStrategy.FIXED, "en", (), 3, 0, 0.0, ())
    chunks = IntelligentChunker(target_chars=500, overlap_chars=20).chunk(
        "document", document, analysis
    )

    assert chunks[0].metadata["source_pages"] == (1, 2, 3)
    assert DocumentPipeline._chunk_statistics(chunks)["page_coverage"] == 3.0


def test_ocr_metrics_measure_diacritics_boundaries_and_provenance():
    report = evaluate_extraction_pair(
        "نَصٌّ عربيٌّ",
        "نص عربي",
        expected_pages=(1, 2, 3),
        attributed_pages=(1, 2, 3),
    )

    assert report["cer_with_diacritics"] > report["cer_without_diacritics"]
    assert report["word_boundary_precision"] == 0.0
    assert report["page_provenance_accuracy"] == 1.0
