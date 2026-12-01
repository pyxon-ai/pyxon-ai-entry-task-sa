"""Causal questions: routing, preceding-context expansion and the answer's source budget."""

import pytest
from test_rag_benchmark import FakeEmbedder, FakeVectors

from pyxon_parser.chunking import IntelligentChunker
from pyxon_parser.intents import QueryIntent, QueryIntentRouter
from pyxon_parser.models import RetrievalResult
from pyxon_parser.pipeline import DocumentPipeline
from pyxon_parser.question_analysis import analyze_question
from pyxon_parser.semantic import MAX_ANSWER_SOURCES, SemanticAnalyzer
from pyxon_parser.storage import SQLStore


@pytest.mark.parametrize(
    "question",
    [
        "ما الأسباب التي أدت إلى ضياع الطفل في السوق؟",
        "ما الذي أدى إلى غضب التاجر؟",
        "ما هي أسباب التلوث؟",
        "ما سبب تأخر القطار؟",
        "لماذا تأخر القطار؟",
        "What led to the outage?",
        "What were the reasons for the delay?",
    ],
)
def test_cause_phrasings_route_to_causal_qa(question):
    assert analyze_question(question).kind == "causal"
    assert QueryIntentRouter().route(question) == QueryIntent.CAUSAL_QA


@pytest.mark.parametrize(
    ("question", "intent"),
    [
        ("ما تعريف الخوارزمية؟", QueryIntent.DEFINITION),
        ("ما هو التعلم الآلي؟", QueryIntent.DEFINITION),
        ("قارن بين الطريقتين", QueryIntent.COMPARISON),
        ("what is retrieval?", QueryIntent.DEFINITION),
    ],
)
def test_non_causal_questions_keep_their_intent(question, intent):
    assert QueryIntentRouter().route(question) == intent


FILLER = [
    f"وصف المشهد رقم {n}: كانت النخيل والآبار والجبال {n} تمتد على مد البصر. " * 5
    for n in range(12)
]
PLOT = [
    "دبّر الوكيل خطة سرية مع اللصوص ليأخذ نصيبا من البضاعة. " * 6,
    "وفي الليلة الموعودة ترك الوكيل الحراسة وفتح الطريق للصوص. " * 6,
    "وفي الصباح اكتشف التاجر ضياع القافلة كلها في الصحراء. " * 6,
]
PARAGRAPHS = [*FILLER[:6], *PLOT, *FILLER[6:]]


def _pipeline(tmp_path, model="test-model"):
    pipeline = DocumentPipeline(
        embedder=FakeEmbedder(),
        sql=SQLStore(tmp_path / "causal.db"),
        vectors=FakeVectors(),
        chunker=IntelligentChunker(target_chars=400, overlap_chars=0),
        semantic_analyzer=SemanticAnalyzer(model=model),
    )
    result = pipeline.ingest("story.txt", "\n\n".join(PARAGRAPHS).encode(), run_semantic=False)
    return pipeline, result.document_id


def test_preceding_chunks_returns_the_window_in_document_order(tmp_path):
    pipeline, document_id = _pipeline(tmp_path)
    rows = pipeline.sql.document_chunks(document_id)
    anchor = rows[3]

    window = pipeline.sql.preceding_chunks(anchor["id"], 2)

    assert [row["position"] for row in window] == [1, 2, 3]
    assert pipeline.sql.preceding_chunks(rows[0]["id"], 3)[0]["id"] == rows[0]["id"]


def test_causal_answer_context_gets_the_passages_before_the_event(tmp_path):
    pipeline, document_id = _pipeline(tmp_path)
    question = "ما الأسباب التي أدت إلى ضياع القافلة؟"

    _, results, intent = pipeline.respond(question, document_id=document_id, limit=1)

    assert intent == QueryIntent.CAUSAL_QA
    positions = {row["id"]: row["position"] for row in pipeline.sql.document_chunks(document_id)}
    expanded = [r for r in results if r.metadata.get("context_expansion")]
    ranked = [r for r in results if not r.metadata.get("context_expansion")]
    assert results[: len(ranked)] == ranked  # ranked citations keep their numbers
    assert expanded, "the passages leading up to the event are added"
    rows = pipeline.sql.document_chunks(document_id)
    assert len(rows) == len(PARAGRAPHS)  # one chunk per paragraph at this size
    event = next(row["position"] for row in rows if "ضياع القافلة" in row["text"])
    plot = {row["position"] for row in rows if "الوكيل" in row["text"]}
    assert plot == {event - 2, event - 1}
    assert {positions[r.chunk_id] for r in results} >= plot | {event}
    anchor = [r for r in expanded if r.metadata["context_expansion"] == "causal_anchor"]
    assert all(positions[r.chunk_id] == event for r in anchor)
    assert len({r.chunk_id for r in results}) == len(results)


def test_local_extractive_mode_keeps_the_plain_ranked_context(tmp_path):
    pipeline, document_id = _pipeline(tmp_path, model="")

    _, results, intent = pipeline.respond(
        "ما الأسباب التي أدت إلى ضياع القافلة؟", document_id=document_id, limit=2
    )

    assert intent == QueryIntent.CAUSAL_QA
    assert len(results) == 2
    assert not any(r.metadata.get("context_expansion") for r in results)


def test_non_causal_questions_get_no_expansion(tmp_path):
    pipeline, document_id = _pipeline(tmp_path)

    _, results, _ = pipeline.respond("من هو التاجر؟", document_id=document_id, limit=2)

    assert not any(r.metadata.get("context_expansion") for r in results)


def test_grounded_answer_receives_every_retrieved_passage_up_to_the_cap():
    sent = {}

    class Client:
        def chat_json(self, messages, operation):
            sent["context"] = messages[-1]["content"]
            return {"answer": "جواب", "citations": [1], "answerable": True, "partial": False}

    analyzer = SemanticAnalyzer(model="test-model")
    analyzer.client = Client()
    results = [
        RetrievalResult(f"c{i}", "d", f"نص المصدر رقم {i}", 1.0, metadata={})
        for i in range(MAX_ANSWER_SOURCES + 3)
    ]

    analyzer.answer("ما الأسباب التي أدت إلى ذلك؟", results)

    assert f"[المصدر {MAX_ANSWER_SOURCES}]" in sent["context"]
    assert f"[المصدر {MAX_ANSWER_SOURCES + 1}]" not in sent["context"]
    assert MAX_ANSWER_SOURCES >= 11  # 8 ranked + 3 causal context passages
