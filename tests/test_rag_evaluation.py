from pyxon_parser.models import AnswerStatus, GeneratedAnswer, RetrievalResult
from pyxon_parser.rag_evaluation import _matches, validate_answer_citations


def test_matches_supports_any_and_all_terms():
    text = "ظهرت آثار أقدام الأرنب قرب الحديقة"
    assert _matches(text, ("آثار", "أقدام"), "all")
    assert _matches(text, ("غير موجود", "الأرنب"), "any")
    assert not _matches(text, ("غير موجود", "مفقود"), "any")


def test_citation_validation_rejects_out_of_range():
    answer = GeneratedAnswer(
        "إجابة",
        (2,),
        "test",
        status=AnswerStatus.ANSWER_FOUND,
    )
    result = RetrievalResult("c1", "d1", "نص", 1.0)
    report = validate_answer_citations(object(), answer, [result])
    assert not report["valid"]
    assert report["checks"][0]["errors"] == ["out_of_range"]
