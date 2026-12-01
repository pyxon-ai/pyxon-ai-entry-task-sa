import json

import pytest

from pyxon_parser.arabic import normalize_for_search, strip_diacritics
from pyxon_parser.models import AnswerStatus, Chunk, ParsedDocument, RetrievalResult, TextBlock
from pyxon_parser.semantic import SemanticAnalyzer


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def read(self):
        return json.dumps(self.payload, ensure_ascii=False).encode()


def document():
    return ParsedDocument(
        "story.txt",
        "text/plain",
        [TextBlock("الملك النجار قصة عن العمل والإخلاص للوطن.")],
        "a" * 64,
    )


def test_local_fallback_does_not_mislabel_keywords_as_semantic_concepts():
    summary = SemanticAnalyzer(model="").analyze(document(), ("الملك النجار",))

    assert summary.model == "local-fallback"
    assert summary.concepts == ()
    assert "الكلمات المفتاحية" in summary.core_idea


def test_local_answer_selects_the_sentence_that_matches_the_question():
    results = [
        RetrievalResult(
            "chunk-1",
            "document-1",
            "مقدمة القصة. بطرس الأكبر هو أعظم قياصرة الروس وأول من نهض بروسيا.",
            0.9,
        ),
        RetrievalResult(
            "chunk-2",
            "document-1",
            "بطرس الأكبر وهو بملابس النجارين في ساحة بناء السفن على الساحل.",
            0.8,
        ),
    ]

    answer = SemanticAnalyzer(model="").answer("من هو بطرس الأكبر؟", results)

    assert answer.text == "بطرس الأكبر هو أعظم قياصرة الروس وأول من نهض بروسيا"
    assert answer.citations == (1,)
    assert answer.model == "local-extractive"


def test_model_failure_keeps_a_valid_local_answer_status():
    def unavailable(*_args, **_kwargs):
        raise OSError("offline")

    results = [
        RetrievalResult("chunk-1", "document-1", "الرياض عاصمة المملكة العربية السعودية.", 0.9)
    ]
    answer = SemanticAnalyzer(
        model="remote-model",
        base_url="https://example.test/v1",
        api_key="secret",
        requester=unavailable,
    ).answer("ما عاصمة المملكة العربية السعودية؟", results)

    assert answer.answerable is True
    assert answer.status == AnswerStatus.ANSWER_FOUND
    assert answer.generation_model_status == "unavailable"
    assert answer.analysis_mode == "local_extractive_fallback"


def test_local_answer_abstains_when_requested_entity_birthplace_is_missing():
    results = [
        RetrievalResult(
            "chunk-1",
            "document-1",
            "بطرس الأكبر قائد روسي. وُلد ميكائيل في موسكو.",
            0.9,
        )
    ]

    answer = SemanticAnalyzer(model="").answer("أين وُلد بطرس الأكبر؟", results)

    assert answer.answerable is False
    assert answer.citations == ()
    assert "لم يذكر المستند مكان ولادة بطرس الأكبر صراحةً" in answer.text


def _local(question: str, *texts: str):
    results = [
        RetrievalResult(f"chunk-{i}", "document-1", text, 1.0 - i / 10)
        for i, text in enumerate(texts, 1)
    ]
    return SemanticAnalyzer(model="").answer(question, results)


def test_local_answer_matches_attached_clitics_and_paraphrase():
    # "اسم" vs "اسمه", "الزمان" vs "زمان": every content word used to be required verbatim.
    answer = _local(
        "ما اسم الملك العظيم الذي عاش في قديم الزمان؟",
        "عاشَ فِي قَدِيمِ الزَّمانِ، مَلِكٌ عَظِيمُ الشَّأْنِ، اسْمُهُ «حَبُّ الرُّمَّانِ». وَكانَ الْأَخْيارُ يُحِبُّونَهُ.",
    )
    assert answer.answerable and answer.citations == (1,)
    # Answers keep the source diacritics; compare on the bare letters.
    assert "حب الرمان" in strip_diacritics(answer.text)
    assert "حَبُّ" in answer.text


def test_local_answer_uses_adjacent_sentence_for_the_rare_question_term():
    answer = _local(
        "ما اسم زوجة الملك حب الرمان؟",
        "عاش ملك عظيم الشأن اسمه «حب الرمان». وكان الأخيار يحبونه لعدله وطيبته. "
        "وكانت زوجه الملكة «لؤلؤة» مثله براعة وعقلا.",
    )
    assert answer.answerable
    assert "لؤلؤة" in answer.text


def test_local_answer_handles_english_function_words():
    answer = _local(
        "Which vector database is used for dense semantic retrieval?",
        "Vector Storage\n\nQdrant is used as the vector database for dense semantic retrieval. "
        "SQLite stores document metadata.",
    )
    assert answer.answerable and answer.citations == (1,)
    assert answer.text.startswith("Qdrant is used")


def test_local_answer_routes_min_ayna_as_origin_not_person():
    answer = _local(
        "من أين جاء الضابط برسالة خطيرة؟",
        "الضابط: لَقَدْ جِئْتُ بِرسالةٍ خَطِيرةٍ مِنْ «بطرسبرج»، وَهِيَ جَدِيرةٌ بِعنايَتِكم.",
    )
    assert answer.answerable
    assert "بطرسبرج" in answer.text


def test_local_answer_still_abstains_on_partial_unrelated_overlap():
    answer = _local(
        "What is the capital of France?",
        "Dense and sparse rankings are combined with Reciprocal Rank Fusion.",
    )
    assert answer.answerable is False and answer.citations == ()
    answer = _local("ما عاصمة مصر؟", "الرياض هي عاصمة المملكة العربية السعودية.")
    assert answer.answerable is False


def test_local_answer_handles_english_reason_and_explicit_missing_fact():
    reason = _local(
        "Why was the Aurora-7 telescope installed?",
        "Aurora-7 was installed in March 2023. It was installed to track near-Earth asteroids.",
    )
    assert reason.answerable and "near-Earth asteroids" in reason.text

    missing = _local(
        "What was the purchase price of Aurora-7?",
        "This document does not state the telescope's purchase price.",
    )
    assert not missing.answerable
    assert missing.status == AnswerStatus.NOT_FOUND_IN_DOCUMENT


def test_local_answer_handles_arabic_lead_and_relationship_questions():
    lead = _local(
        "من يقود مبادرة مرصد المياه؟",
        "تقود المبادرة الدكتورة سلمى الراشد بالتعاون مع فريق هندسة البيئة.",
    )
    assert lead.answerable and "سلمى الراشد" in lead.text

    relation = _local(
        "ما علاقة ميكائيل ببطرس؟",
        "كان ميكائيل صديق بطرس ورفيقه الأمين في هولندا.",
    )
    assert relation.answerable and "صديق" in relation.text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("API architecture installation configuration", "technical_documentation"),
        ("المادة الأولى من القانون، ويلتزم الطرف بتنفيذها.", "legal_document"),
        ("منهجية البحث ثم نتائج البحث وقائمة المراجع", "academic_research"),
        ("تقرير الإيرادات والاستراتيجية ومؤشرات الأداء", "business_report"),
        ("أهداف الدرس ثم تمارين وأسئلة للمراجعة", "educational_textbook"),
        ("الفصل الأول من قصة، ثم قال البطل", "literary_story"),
        ("مقال قصير عن موضوع عام", "general_article"),
    ],
)
def test_document_type_detection_supports_multiple_domains(text, expected):
    analyzer = SemanticAnalyzer(model="")
    parsed = ParsedDocument("document.txt", "text/plain", [TextBlock(text)], "c" * 64)

    assert analyzer._document_type(parsed) == expected


def test_literary_structure_outweighs_incidental_legal_word():
    text = (
        "الفصل الأول من القصة. قال بطرس لصديقه: هيا إلى العمل. "
        "فقال الصديق: سأتعلم صناعة السفن. وردت كلمة المادة عرضًا."
    )
    parsed = ParsedDocument("story.txt", "text/plain", [TextBlock(text)], "d" * 64)

    assert SemanticAnalyzer(model="")._document_type(parsed) == "literary_story"


# --------------------------------------------------------- hierarchical analysis (mocked)
_STORY = (
    "قال بطرس لصديقه ميكائيل: إن الواجب الوطني هو المهيمن على كل رجل. "
    "وكان بطرس يعمل نجارًا في مصنع السفن بهولندا ليتعلم الصناعة. "
    "ثم عاد إلى روسيا فأنشأ مدينة جديدة على البحر."
)


def _chunks():
    return [
        Chunk(
            f"c{index}",
            "doc",
            index,
            text,
            normalize_for_search(text),
            page_start=index + 3,
            section="الفصل الأول",
            metadata={"content_role": "body"},
        )
        for index, text in enumerate(_STORY.split(". "))
    ]


def _reply(payload):
    return {
        "choices": [{"message": {"content": json.dumps(payload, ensure_ascii=False)}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
    }


def test_hierarchical_analysis_grounds_concepts_in_source_spans():
    section = {
        "section_summary": "يحث بطرس صديقه على الواجب الوطني ويتعلم صناعة السفن.",
        "concepts": [
            {
                "title": "الواجب الوطني",
                "description": "تقديم خدمة الوطن على المصلحة الشخصية.",
                "category": "value",
                # the model re-types the quote with guillemets and its own diacritics
                "evidence": ["«الواجبُ الوطنيُّ هو المهيمن على كل رجل»"],
            },
            {
                "title": "اختراع",
                "description": "مفهوم لا أثر له في النص.",
                "category": "concept",
                "evidence": ["اخترع بطرس آلة طائرة عجيبة"],
            },
        ],
        "entities": [{"name": "بطرس", "type": "person", "evidence": ["وكان بطرس يعمل نجارًا"]}],
        "topics": [],
    }
    merged = {
        "document_type": "literary_story",
        "language": "ar",
        "title": "الملك النجار",
        "author": None,
        "summary": "يحث بطرس صديقه ميكائيل على الواجب الوطني ويتعلم صناعة السفن في هولندا.",
        "summary_sources": ["S1"],
        "central_idea": "الواجب الوطني يدفع بطرس إلى العمل في مصنع السفن.",
        "central_idea_sources": ["S1.C1"],
        "key_concepts": [
            {
                "title": "الواجب الوطني",
                "description": "خدمة الوطن أولًا",
                "category": "value",
                "sources": ["S1.C1"],
            },
            {
                "title": "مفهوم مختلق",
                "description": "لا مصدر له",
                "category": "concept",
                "sources": ["S9.C9"],
            },
        ],
        "entities": [{"name": "بطرس", "type": "person", "sources": ["S1.E1"]}],
        "topics": [],
        "suggested_questions": [
            {"question": "لماذا عمل بطرس نجارًا؟", "type": "causal", "sources": ["S1"]}
        ],
    }
    replies = iter([_reply(section), _reply(merged)])
    analyzer = SemanticAnalyzer(
        model="test-model",
        base_url="https://example.test/v1",
        api_key="secret",
        requester=lambda *_a, **_k: FakeResponse(next(replies)),
    )
    parsed = ParsedDocument("king.pdf", "application/pdf", [TextBlock(_STORY)], "a" * 64)

    summary = analyzer.analyze(parsed, (), _chunks())

    assert summary.status == "complete"
    assert [concept.name for concept in summary.concepts] == ["الواجب الوطني"]
    concept = summary.concepts[0]
    # The evidence is the source span (no model-added marks, no guillemets).
    assert concept.evidence[0] == "الواجب الوطني هو المهيمن على كل رجل"
    assert concept.source_pages == (3,)
    assert summary.entities[0].name == "بطرس"
    assert summary.central_idea_evidence[0]["chunk_id"] == "c0"
    assert summary.diagnostics["rejected_ungrounded"]["sections"] == 1
    assert summary.diagnostics["rejected_ungrounded"]["key_concepts"] == 1
    assert summary.diagnostics["usage"]["requests"] == 2
    assert summary.diagnostics["usage"]["prompt_tokens"] == 200
    assert summary.diagnostics["coverage"]["analysed_char_ratio"] == 1.0
    assert summary.diagnostics["central_idea_support"]["ratio"] == 1.0


def test_claim_support_flags_prose_absent_from_the_source():
    from pyxon_parser.document_analysis import claim_support

    vocabulary = set(normalize_for_search(_STORY).replace(".", " ").replace(":", " ").split())
    result = claim_support(
        "يعمل بطرس نجارا في مصنع السفن. اكتشف العلماء دواء جديدا للسرطان.", vocabulary
    )

    assert result["claims"] == 2
    assert result["supported"] == 1
    assert result["unsupported_claims"] == ["اكتشف العلماء دواء جديدا للسرطان."]


def test_semantic_failure_is_reported_not_silent():
    def invalid_key(*_a, **_k):
        import io
        import urllib.error

        raise urllib.error.HTTPError(
            "https://example.test/v1/chat/completions",
            401,
            "Unauthorized",
            {},
            io.BytesIO(b'{"error": {"code": "invalid_api_key", "message": "bad key"}}'),
        )

    analyzer = SemanticAnalyzer(
        model="test-model", base_url="https://example.test/v1", api_key="k", requester=invalid_key
    )
    parsed = ParsedDocument("king.pdf", "application/pdf", [TextBlock(_STORY)], "a" * 64)

    summary = analyzer.analyze(parsed, (), _chunks())

    assert summary.status == "failed"
    assert summary.diagnostics["error"]["kind"] == "invalid_api_key"
    assert "مفتاح API" in summary.diagnostics["error"]["message"]


def test_sections_cover_every_chunk_without_truncation():
    from pyxon_parser.document_analysis import build_sections

    chunks = [
        Chunk(
            f"chunk-{index}",
            "doc-1",
            index,
            f"section marker {index} " + ("content " * 100),
            f"section marker {index} " + ("content " * 100),
            page_start=index + 1,
            metadata={"content_role": "body"},
        )
        for index in range(30)
    ]
    chunks.insert(
        0,
        Chunk(
            "front",
            "doc-1",
            -1,
            "الناشر مؤسسة هنداوي",
            "الناشر مؤسسة هنداوي",
            metadata={"content_role": "front_matter"},
        ),
    )

    sections, coverage = build_sections(chunks, budget=4_000)

    combined = "\n".join(section.text for section in sections)
    assert len(sections) > 1
    assert all(f"section marker {index} " in combined for index in range(30))
    assert "هنداوي" not in combined
    assert coverage["excluded_chunks"] == 1


def test_output_language_follows_the_document():
    from pyxon_parser.document_analysis import detect_output_language

    assert detect_output_language(["Laptops are lent for fourteen days."]) == "en"
    assert detect_output_language(["كان للذئب حديقة صغيرة."]) == "ar"
    # Mixed Arabic report with English terms stays Arabic.
    assert detect_output_language(["ارتفع زمن الاستجابة latency في واجهة Payments API"]) == "ar"


def test_english_document_is_analysed_with_an_english_output_instruction():
    sent = []

    def capture(request, timeout):
        import io
        import urllib.error

        sent.append(json.loads(request.data))
        raise urllib.error.HTTPError(
            "https://example.test/v1/chat/completions", 401, "x", {}, io.BytesIO(b"{}")
        )

    text = "Laptops are lent for fourteen days and hotspots for seven days. " * 5
    chunk = Chunk("c0", "d", 0, text, text, page_start=1, metadata={"content_role": "body"})
    analyzer = SemanticAnalyzer(
        model="m", base_url="https://example.test/v1", api_key="k", requester=capture
    )

    with pytest.raises(Exception):  # noqa: B017 - the 401 is expected; we inspect the request
        analyzer.analyze_document(
            ParsedDocument("policy.txt", "text/plain", [TextBlock(text)], "b" * 64), [chunk]
        )

    system = sent[0]["messages"][0]["content"]
    assert "in English" in system
