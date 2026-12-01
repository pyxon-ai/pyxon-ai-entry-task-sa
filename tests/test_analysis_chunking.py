from pyxon_parser.analysis import ContentAnalyzer
from pyxon_parser.chunking import IntelligentChunker
from pyxon_parser.models import ChunkStrategy, ParsedDocument, TextBlock


def document(*blocks: TextBlock) -> ParsedDocument:
    return ParsedDocument("test.txt", "text/plain", list(blocks), "a" * 64)


def test_uniform_document_uses_fixed_strategy():
    parsed = document(*(TextBlock("فقرة منتظمة تتحدث عن موضوع واحد." * 4) for _ in range(6)))
    analysis = ContentAnalyzer().analyze(parsed)
    assert analysis.strategy == ChunkStrategy.FIXED
    assert analysis.language == "ar"


def test_structured_document_uses_dynamic_strategy_and_preserves_sections():
    parsed = document(
        TextBlock("الفصل الأول:", kind="heading"),
        TextBlock("مقدمة قصيرة عن النظام."),
        TextBlock("الفصل الثاني:", kind="heading"),
        TextBlock("شرح طويل " * 100),
    )
    analysis = ContentAnalyzer().analyze(parsed)
    chunks = IntelligentChunker(target_chars=300, overlap_chars=40).chunk(
        "document-id", parsed, analysis
    )
    assert analysis.strategy == ChunkStrategy.DYNAMIC
    assert chunks[0].section == "الفصل الأول:"
    assert any(chunk.section == "الفصل الثاني:" for chunk in chunks)
    assert all(chunk.normalized_text for chunk in chunks)


def test_fixed_chunks_overlap_and_do_not_exceed_soft_target():
    text = " ".join(f"Sentence {index}." for index in range(150))
    parsed = document(TextBlock(text))
    analysis = ContentAnalyzer().analyze(parsed)
    chunks = IntelligentChunker(target_chars=300, overlap_chars=40).chunk("doc", parsed, analysis)
    assert len(chunks) > 2
    assert all(len(chunk.text) <= 360 for chunk in chunks)


def test_key_concepts_prefer_repeated_arabic_phrases_over_stray_words():
    parsed = document(
        TextBlock("الملك النجار قابل الجندي ميكائيل."),
        TextBlock("الملك النجار تحدث مع الجندي ميكائيل."),
        TextBlock("عاد الملك النجار إلى القصر."),
    )

    concepts = ContentAnalyzer().analyze(parsed).key_concepts

    assert "الملك النجار" in concepts
    assert "الجندي ميكائيل" in concepts
    assert "الى" not in concepts


def test_key_concepts_exclude_structural_headings_and_limit_noise():
    parsed = document(
        *(TextBlock("الفصل الأول", kind="heading") for _ in range(4)),
        *(TextBlock("الملك النجار قابل بطرس الأكبر.") for _ in range(8)),
        *(TextBlock("ميكائيل عاد إلى موسكو.") for _ in range(8)),
    )

    concepts = ContentAnalyzer().analyze(parsed).key_concepts

    assert "الملك النجار" in concepts
    assert all("الفصل" not in concept for concept in concepts)
    assert len(concepts) <= 8


def test_dialogue_labels_are_not_detected_as_headings_and_short_units_are_merged():
    parsed = document(
        TextBlock("الفصل الأول", page=1),
        TextBlock("الأرنب:", page=1),
        TextBlock("سأذهب إلى الحديقة لأبحث عن الطعام.", page=1),
        TextBlock("الذئب:", page=1),
        TextBlock("سأراقب الطريق وأنتظر عودته.", page=2),
        TextBlock("استعمل الأرنب حيلة ذكية ونجا من الخطر." * 20, page=2),
    )
    analysis = ContentAnalyzer().analyze(parsed)
    chunks = IntelligentChunker(target_chars=500, overlap_chars=60, min_chars=180).chunk(
        "document-id", parsed, analysis
    )

    assert ContentAnalyzer._is_heading("الأرنب:", "paragraph") is False
    assert all(len(chunk.text) >= 180 for chunk in chunks[:-1])
    assert any("الأرنب:" in chunk.text and "سأذهب" in chunk.text for chunk in chunks)


def test_keyword_extraction_filters_attached_arabic_stopwords():
    parsed = document(
        *(TextBlock("وقال الأرنب إن الحديقة مليئة بالكرنب ولم يقترب من الذئب.") for _ in range(5)),
        *(TextBlock("استعمل الأرنب حيلة القطران لينجو من الذئب في الحديقة.") for _ in range(5)),
    )

    analysis = ContentAnalyzer().analyze(parsed)
    keywords = analysis.key_concepts

    assert all(term not in keywords for term in ("وقال", "ولم", "فلم", "منه"))
    # «وقال الأرنب»: the speaker is a character entity, kept apart from keywords.
    assert "الأرنب" in analysis.named_entities
    assert all("الأرنب" not in keyword for keyword in keywords)
    assert any("الحديقة" in keyword or "القطران" in keyword for keyword in keywords)


def test_keywords_drop_weak_candidates_and_fold_possessives():
    parsed = document(
        *(TextBlock("كان للذئب حديقة كبيرة، وأي زائر يرى الحديقة يعجب بها.") for _ in range(3)),
        *(TextBlock("عاد الذئب إلى حديقته فصاح الأرنب أيضا وهكذا انتهى اليوم.") for _ in range(3)),
    )

    keywords = ContentAnalyzer().analyze(parsed).key_concepts
    flat = {word for keyword in keywords for word in keyword.split()}

    assert not flat & {"أي", "وأي", "أيضا", "وهكذا", "حديقته", "فصاح"}
    assert "حديقة" in keywords or any("حديقة" in keyword for keyword in keywords)
