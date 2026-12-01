from __future__ import annotations

import re
from enum import StrEnum
from typing import Any

import numpy as np

from .arabic import normalize_for_search
from .question_analysis import analyze_question


class QueryIntent(StrEnum):
    FACTUAL_QA = "factual_qa"
    ENTITY_QA = "entity_qa"
    DOCUMENT_SUMMARY = "document_summary"
    KEY_CONCEPTS = "key_concepts"
    CENTRAL_IDEA = "central_idea"
    DOCUMENT_METADATA = "document_metadata"
    COMPARISON = "comparison"
    MULTI_HOP_QA = "multi_hop_qa"
    GENERAL_DOCUMENT_QA = "general_document_qa"
    RELATIONSHIP_QA = "relationship_qa"
    ENTITY_DESCRIPTION = "entity_description"
    CHARACTER_ROLE = "character_role"
    DEFINITION = "definition"
    CAUSAL_QA = "causal_qa"


GLOBAL_INTENTS = frozenset(
    {QueryIntent.DOCUMENT_SUMMARY, QueryIntent.KEY_CONCEPTS, QueryIntent.CENTRAL_IDEA}
)

# Dialect question words -> MSA equivalents (search-normalized forms).
_DIALECT = {
    "ايش": "ما",
    "إيش": "ما",
    "وش": "ما",
    "واش": "ما",
    "شو": "ما",
    "شنو": "ما",
    "شنهي": "ما",
    "ايه": "ما",
    "إيه": "ما",
    "اش": "ما",
    "عطني": "اعطني",
    "اعطيني": "اعطني",
    "هات": "اعطني",
    "قلي": "اعطني",
    "قل لي": "اعطني",
}
# Nouns that make a question about the document as a whole.
_DOCUMENT_NOUN = (
    r"(?:ال)?(?:كتاب|قصه|نص|مستند|وثيقه|روايه|مقال|مقاله|درس|بحث|فصل|محاضره|ملف|مسرحيه|"
    r"حكايه|ماده|document|book|story|text|article|paper|chapter|lecture|file)"
)
_TALK = r"(?:يتحدث|يتكلم|تتحدث|تتكلم|يدور|تدور)"
_MAIN = r"(?:الاساسي[هة]|الرييسي[هة]|الرئيسي[هة]|المقصود[هة])"
_CENTRAL_PATTERNS = (
    r"\bالفكر[هة] (?:المحوري[هة]|الرييسي[هة]|الرئيسي[هة]|العام[هة]|الاساسي[هة]|الجوهري[هة])",
    rf"\bفكر[هة] {_DOCUMENT_NOUN}\b",
    r"\b(?:مغزي|المغزي|مغزا|المغزا|مغزى|المغزى)\b",
    rf"\bالرسال[هة] {_MAIN}",
    rf"\b(?:عن ما|عن ماذا|عما|حول ماذا|حول ما) {_TALK} {_DOCUMENT_NOUN}",
    rf"\b{_DOCUMENT_NOUN} {_TALK} (?:عن|حول) ما\b",
    r"\b(?:main|central|core|key|big) (?:idea|message|point|thesis)\b",
    rf"\bwhat (?:is|'s) (?:the|this) {_DOCUMENT_NOUN} about\b",
    r"\bmoral of the (?:story|book)\b",
)
_SUMMARY_PATTERNS = (
    r"\b(?:لخص|لخصي|لخصلي|تلخيص|ملخص|اختصر|اختصري|اختصار|باختصار)\b",
    r"\b(?:الزبد[هة]|زبد[هة]|الخلاص[هة]|خلاص[هة])\b",
    r"\b(?:summari[sz]e|summary|overview|tl;?dr|gist|recap)\b",
)
_CONCEPT_PATTERNS = (
    r"\b(?:المفاهيم|مفاهيم|المحاور|محاور)\b",
    r"\b(?:اهم|ابرز) (?:الافكار|الأفكار|النقاط|المواضيع|الموضوعات|القيم|الدروس|العبر)\b",
    r"\bالافكار (?:الرييسي[هة]|الرئيسي[هة]|الاساسي[هة]|المهم[هة])\b",
    r"\b(?:القيم|الدروس|العبر) (?:المستفاد[هة]|التي يقدمها|التي يطرحها)",
    r"\b(?:key|main|core) (?:concepts|ideas|themes|points|topics|takeaways)\b",
    r"\b(?:themes|takeaways)\b",
)
_METADATA_PHRASES = (
    "عدد صفحات",
    "كم عدد الصفحات",
    "كم صفحه",
    "نوع المستند",
    "اسم المستند",
    "لغه المستند",
    "لغة المستند",
    "document type",
    "page count",
    "how many pages",
    "document metadata",
)

# Prototype questions for the semantic (embedding) classifier. They describe the
# *kind* of request, never a particular document or answer.
_PROTOTYPES: dict[str, tuple[str, ...]] = {
    QueryIntent.CENTRAL_IDEA.value: (
        "ما الفكرة المحورية للكتاب؟",
        "ما المغزى من القصة؟",
        "ما الرسالة التي يريد الكاتب إيصالها؟",
        "عن ماذا يتحدث هذا النص؟",
        "إيش فكرة الكتاب؟",
        "What is the main idea of this document?",
        "What is this book about?",
    ),
    QueryIntent.DOCUMENT_SUMMARY.value: (
        "لخص الكتاب",
        "اختصر لي القصة",
        "أعطني ملخصًا للمستند",
        "اعطني الزبدة",
        "Summarize the document",
        "Give me a short overview of the text",
    ),
    QueryIntent.KEY_CONCEPTS.value: (
        "ما المفاهيم الأساسية في الكتاب؟",
        "ما أهم الأفكار في النص؟",
        "ما القيم والدروس التي تقدمها القصة؟",
        "What are the key concepts?",
        "List the main themes of the document",
    ),
    "specific": (
        "ماذا كان يزرع الفلاح في حقله؟",
        "لماذا عاد الرجل إلى بيته؟",
        "من هو صديق البطل؟",
        "متى بدأ المشروع؟",
        "كم عدد الحساسات؟",
        "أين يقع المصنع؟",
        "كيف نجا الأرنب من الفخ؟",
        "ما فكرة الذئب للانتقام من الأرنب؟",
        "ما العلاقة بين الشخصيتين؟",
        "What did the engineer calibrate?",
        "Why was the telescope installed?",
        "Who leads the project?",
    ),
}


def _normalize(query: str) -> str:
    text = normalize_for_search(query)
    text = re.sub(r"[؟?!.,،:؛]", " ", text).replace("ة", "ه")
    for dialect, standard in _DIALECT.items():
        text = re.sub(rf"(?<!\w){re.escape(normalize_for_search(dialect))}(?!\w)", standard, text)
    return f" {' '.join(text.split())} "


class QueryIntentRouter:
    """Bilingual intent router: deterministic rules first, then (when an embedder is
    available) a semantic nearest-prototype classifier for document-wide requests that
    the rules did not recognise. Every decision is recorded in ``last_decision``."""

    def __init__(
        self, embedder: Any | None = None, threshold: float = 0.62, margin: float = 0.05
    ) -> None:
        self.embedder = embedder
        self.threshold = threshold
        self.margin = margin
        self._prototype_vectors: dict[str, np.ndarray] | None = None
        self.last_decision: dict[str, Any] = {}

    def route(self, query: str) -> QueryIntent:
        intent, method = self._rules(query)
        decision: dict[str, Any] = {"method": method, "normalized_query": _normalize(query).strip()}
        if intent == QueryIntent.GENERAL_DOCUMENT_QA and self.embedder is not None:
            semantic, scores = self._semantic(query)
            decision["semantic_scores"] = scores
            if semantic is not None:
                intent, decision["method"] = semantic, "semantic_prototype"
        decision["intent"] = intent.value
        self.last_decision = decision
        return intent

    # ------------------------------------------------------------------ rules
    def _rules(self, query: str) -> tuple[QueryIntent, str]:
        normalized = _normalize(query)
        if any(phrase in normalized for phrase in _METADATA_PHRASES):
            return QueryIntent.DOCUMENT_METADATA, "rule:metadata"
        if any(re.search(pattern, normalized) for pattern in _SUMMARY_PATTERNS):
            return QueryIntent.DOCUMENT_SUMMARY, "rule:summary"
        if any(re.search(pattern, normalized) for pattern in _CONCEPT_PATTERNS):
            return QueryIntent.KEY_CONCEPTS, "rule:concepts"
        if any(re.search(pattern, normalized) for pattern in _CENTRAL_PATTERNS):
            return QueryIntent.CENTRAL_IDEA, "rule:central_idea"
        kind = analyze_question(query).kind
        if kind == "role":
            return QueryIntent.CHARACTER_ROLE, "rule:role"
        if any(
            phrase in normalized
            for phrase in (
                "ما علاقة",
                "ما علاقه",
                "العلاقة بين",
                "العلاقه بين",
                "علاقته",
                "علاقتها",
                "دور ",
                "relationship",
                "work together",
                "related to",
                "role of",
            )
        ):
            return QueryIntent.RELATIONSHIP_QA, "rule:relationship"
        if any(term in normalized for term in ("قارن", "مقارنة", "مقارنه", "الفرق بين", "compare")):
            return QueryIntent.COMPARISON, "rule:comparison"
        question_count = sum(
            normalized.count(f" {term} ") for term in ("لماذا", "كيف", "اين", "why", "how", "where")
        )
        if question_count >= 2 or any(f" {term} " in normalized for term in ("ثم", "وعلاقته")):
            return QueryIntent.MULTI_HOP_QA, "rule:multi_hop"
        if kind == "entity_description":
            return QueryIntent.ENTITY_DESCRIPTION, "rule:entity_description"
        if kind == "definition":
            return QueryIntent.DEFINITION, "rule:definition"
        if kind == "causal":
            return QueryIntent.CAUSAL_QA, "rule:causal"
        stripped = normalized.lstrip()
        if any(stripped.startswith(prefix) for prefix in ("من ", "اين ", "who ", "where ")):
            return QueryIntent.ENTITY_QA, "rule:entity"
        if any(
            stripped.startswith(prefix)
            for prefix in ("متي ", "كم ", "لماذا ", "كيف ", "what ", "when ", "why ", "how ")
        ):
            return QueryIntent.FACTUAL_QA, "rule:factual"
        return QueryIntent.GENERAL_DOCUMENT_QA, "fallback"

    # --------------------------------------------------------------- semantic
    def _vectors(self) -> dict[str, np.ndarray]:
        if self._prototype_vectors is None:
            self._prototype_vectors = {
                label: np.asarray(self.embedder.documents(list(examples)), dtype=np.float32)
                for label, examples in _PROTOTYPES.items()
            }
        return self._prototype_vectors

    def _semantic(self, query: str) -> tuple[QueryIntent | None, dict[str, float]]:
        try:
            vector = np.asarray(self.embedder.query(query), dtype=np.float32)
            scores = {
                label: float(np.max(matrix @ vector)) for label, matrix in self._vectors().items()
            }
        except Exception:  # noqa: BLE001 - the rules remain the fallback
            return None, {}
        rounded = {label: round(score, 3) for label, score in scores.items()}
        label, best = max(
            ((label, score) for label, score in scores.items() if label != "specific"),
            key=lambda item: item[1],
        )
        if best >= self.threshold and best - scores["specific"] >= self.margin:
            return QueryIntent(label), rounded
        return None, rounded
