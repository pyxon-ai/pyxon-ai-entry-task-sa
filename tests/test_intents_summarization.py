from pyxon_parser.intents import QueryIntent, QueryIntentRouter
from pyxon_parser.models import AnswerStatus, RetrievalResult
from pyxon_parser.summarization import LocalExtractiveSummarizer


def test_query_intent_router_supports_arabic_and_english():
    router = QueryIntentRouter()

    assert router.route("لخص أهم ما ورد في المستند") == QueryIntent.DOCUMENT_SUMMARY
    assert router.route("كم عدد صفحات المستند؟") == QueryIntent.DOCUMENT_METADATA
    assert router.route("ما المفاهيم الرئيسية؟") == QueryIntent.KEY_CONCEPTS
    assert router.route("ما الفكرة المحورية؟") == QueryIntent.CENTRAL_IDEA
    assert router.route("قارن بين بطرس وميكائيل") == QueryIntent.COMPARISON
    assert router.route("ما علاقة موسكو بأحداث القصة؟") == QueryIntent.RELATIONSHIP_QA
    assert router.route("Where was Michael born?") == QueryIntent.ENTITY_QA
    assert (
        router.route("How do Maya Chen and Daniel Brooks work together?")
        == QueryIntent.RELATIONSHIP_QA
    )
    assert router.route("Summarize this document") == QueryIntent.DOCUMENT_SUMMARY


def test_local_extractive_summary_covers_multiple_document_sections():
    sources = [
        RetrievalResult(
            f"chunk-{index}",
            "document-1",
            text,
            1.0,
            metadata={"page_start": index},
        )
        for index, text in enumerate(
            (
                "بدأ بطرس رحلته إلى هولندا ليتعلم صناعة السفن وخدمة وطنه.",
                "عمل بطرس بين النجارين وتعلم منهم أسرار الصناعة بجد ومثابرة.",
                "واجه ميكائيل صعوبات الجندية وحافظ على صداقته القديمة.",
                "عاد بطرس إلى روسيا واستفاد من الخبرة التي اكتسبها في بناء السفن.",
            ),
            1,
        )
    ]

    answer = LocalExtractiveSummarizer().summarize(sources, max_sentences=4)

    assert answer.status == AnswerStatus.ANSWER_FOUND
    assert answer.intent == "document_summary"
    assert answer.text.startswith("ملخص استخراجي:")
    assert "هولندا" in answer.text
    assert "روسيا" in answer.text
    assert len(answer.citations) >= 2
