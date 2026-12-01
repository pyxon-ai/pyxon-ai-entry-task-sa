from pyxon_parser.arabic import (
    detect_language,
    diacritic_diagnostics,
    format_arabic_display,
    normalize_for_display,
    normalize_for_search,
    reconstruct_pdf_line,
    strip_diacritics,
)


def test_display_modes_do_not_change_source_default():
    source = "الشَّدَّةُ وَالْحَرَكَاتُ"
    assert format_arabic_display(source) == source
    assert "ّ" in format_arabic_display(source, "partial")
    assert "َ" not in format_arabic_display(source, "partial")
    assert format_arabic_display(source, "none") == "الشدة والحركات"


def test_diacritic_diagnostics_report_detached_and_duplicate_marks():
    signals = diacritic_diagnostics("َسََّلام")
    assert signals["detached_marks"] == 1
    assert signals["duplicate_marks"] == 1


def test_arabic_diacritics_are_removed_only_in_search_form():
    original = "الرِّياضُ عاصِمَةُ السُّعُودِيَّةِ"
    normalized = normalize_for_search(original)
    assert original == "الرِّياضُ عاصِمَةُ السُّعُودِيَّةِ"
    assert normalized == "الرياض عاصمة السعودية"
    assert strip_diacritics("قُرْآن") == "قرآن"


def test_language_detection_handles_arabic_and_mixed_text():
    assert detect_language("هذه جملة عربية كاملة") == "ar"
    assert detect_language("Arabic العربية") == "mixed"
    assert detect_language("This is plain English text about the storage of documents.") == "en"
    assert detect_language("Ceci est un texte français sans mots anglais.") == "other"


def test_pdf_arabic_presentation_forms_are_searchable():
    presentation_form = "اﳌﻠﻚ اﻟﻨﺠﺎر"

    assert normalize_for_search(presentation_form) == "الملك النجار"
    assert detect_language(presentation_form) == "ar"


def test_pdf_word_order_and_internal_space_artifacts_are_repaired_for_search():
    assert normalize_for_search("امللك النجار الص ديق") == "الملك النجار الصديق"


def test_presentation_forms_are_normalized_for_display_without_losing_diacritics():
    assert normalize_for_display("ﺑﻄﺮس اﻷﻛﱪُ") == "بطرس الأكبرُ"


def test_pdf_line_reconstruction_uses_rtl_coordinates_without_reversing_words():
    words = [(300.0, "ﺑﻄﺮس"), (220.0, "اﻷﻛﱪ"), (160.0, "وﻫﻮ"), (80.0, "ﺑﻤﻼﺑﺲ")]

    assert reconstruct_pdf_line(words) == "بطرس الأكبر وهو بملابس"


def test_pdf_line_reconstruction_merges_glyph_fragments_using_real_gaps():
    glyphs = [
        (300.0, 310.0, "ب"),
        (290.0, 300.0, "ط"),
        (280.0, 290.0, "ر"),
        (270.0, 280.0, "س"),
        (240.0, 250.0, "ا"),
        (230.0, 240.0, "ل"),
        (220.0, 230.0, "أ"),
        (210.0, 220.0, "ك"),
        (200.0, 210.0, "ب"),
        (190.0, 200.0, "ر"),
    ]

    assert reconstruct_pdf_line(glyphs) == "بطرس الأكبر"
