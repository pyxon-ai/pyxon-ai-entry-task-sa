"""Question frames: what is being asked, about what, and which attribute.

The router in ``intents.py`` decides *where* a question goes (document-wide
summary, retrieval, metadata). This module decides *what would count as an
answer*: the question kind, the content terms that carry meaning, and the
words that only frame the question ("ما المقصود بـ", "كما ورد في المستند",
"in the story") and must never be matched against evidence. Treating such
frame words as content is what let a sentence that merely mentions an entity
pass as an answer (e.g. «كما» in «كما ورد» matching «كما التزقت»).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .arabic import normalize_for_search

_TOKEN = re.compile(r"[A-Za-z0-9_ء-ي]+")

# Interrogatives and particles (search-normalized: no diacritics, bare alef, ى->ي).
QUESTION_WORDS = frozenset(
    {
        "ما", "ماذا", "من", "متي", "اين", "كيف", "لماذا", "كم", "هل", "اي", "ايه", "ايها",
        "هو", "هي", "هم", "هن", "هما", "ماهو", "ماهي", "لم",
        "what", "which", "who", "whom", "whose", "when", "where", "why", "how", "is", "are",
        "was", "were", "do", "does", "did", "can", "could", "often", "many", "much",
    }
)  # fmt: skip

# Words that describe the question or the document rather than its subject.
FRAME_WORDS = frozenset(
    {
        "المقصود", "مقصود", "يقصد", "المراد", "معني", "بمعني", "تعريف", "عرف", "اذكر",
        "اشرح", "وضح", "صف", "اوصف", "حدد", "بين", "تحدث",
        "كما", "حسب", "وفق", "وفقا", "طبقا", "ورد", "وردت", "يرد", "ذكر", "ذكرت", "يذكر",
        "تذكر", "جاء", "القصه", "قصه", "الروايه", "روايه", "النص", "نص", "المستند",
        "مستند", "الوثيقه", "الكتاب", "كتاب", "المقال", "الماده", "الدرس", "الفصل",
        "story", "document", "text", "book", "article", "according", "mentioned",
        "described", "stated", "describe", "explain", "define", "meant", "mean", "means",
        "role", "دور", "relationship", "علاقه", "between", "احداث", "الاحداث", "events",
        "plot",
    }
)  # fmt: skip

FUNCTION_WORDS = frozenset(
    {
        "في", "علي", "الي", "عن", "مع", "او", "ثم", "قد", "لا", "لم", "لن", "ان", "انه",
        "انها", "الذي", "التي", "الذين", "هذا", "هذه", "ذلك", "تلك", "كان", "كانت", "يكون",
        "عند", "كل", "بعض", "غير", "اذا", "لكن", "وما", "فما", "بما", "به", "بها", "له",
        "لها", "منه", "منها", "فيه", "فيها", "عليه", "عليها", "يبلغ", "يبلغه", "تبلغ",
        "the", "a", "an", "of", "for", "to", "in", "on", "at", "by", "with", "from", "and",
        "or", "as", "it", "its", "this", "that", "these", "those", "there", "their", "they",
        "about", "into", "be", "been", "being", "should", "would", "will", "stand",
        # Light/modal verbs: they frame the event rather than name it.
        "اراد", "ارادت", "يريد", "تريد", "تمكن", "تمكنت", "يتمكن", "استطاع", "استطاعت",
        "يستطيع", "حاول", "حاولت", "قام", "قامت", "يمكن", "manage", "managed", "want",
        "wanted",
    }
)  # fmt: skip


@dataclass(frozen=True)
class QuestionFrame:
    query: str
    normalized: str
    kind: str
    content_tokens: tuple[str, ...]
    expects_person: bool = False
    notes: tuple[str, ...] = field(default=())

    @property
    def needs_description(self) -> bool:
        return self.kind in {"entity_description", "definition", "role"}

    @property
    def needs_synthesis(self) -> bool:
        return self.kind in {"role", "relationship", "comparison", "central_idea", "concepts"}


_KIND_PATTERNS: tuple[tuple[str, str], ...] = (
    ("metadata", r"(?:عدد صفحات|كم عدد الصفحات|نوع المستند|اسم المستند|لغه المستند|"
                 r"document type|page count|document metadata)"),
    ("summary", r"(?:\bلخص|\bتلخيص|\bملخص|\bsummari[sz]e|\bsummary\b)"),
    ("central_idea", r"(?:الفكره المحوريه|الفكره الرييسيه|الفكره العامه|central idea|main idea)"),
    ("concepts", r"(?:المفاهيم|مفاهيم|key concepts|main concepts)"),
    ("comparison", r"(?:\bقارن|\bمقارنه|الفرق بين|\bcompare\b|difference between)"),
    ("relationship", r"(?:ما علاقه|العلاقه بين|\bعلاقته\b|\bعلاقتها\b|relationship|related to)"),
    ("role", r"(?:^ما دور\b|\bدور\s|\brole of\b|what role)"),
    ("birthplace", r"(?:اين\s.*(?:ولد|ولاده|مولد)|where was .* born)"),
    ("origin", r"^(?:من اين|where did .* come from)"),
    ("entity_description", r"^(?:من (?:هو|هي|هم|يكون|تكون|كان|كانت)\b|ما المقصود\b|ماذا يقصد\b|"
                           r"صف\b|who (?:is|was|are|were)\b|describe\b)"),
    # Explicit cause phrasings ("ما الأسباب التي أدت إلى…", "what led to…") come before
    # "definition", which would otherwise claim "ما هي الأسباب" / "what are the reasons".
    ("causal", r"(?:\b(?:سبب|السبب|اسباب|الاسباب|العوامل|الدوافع)\b.*\b(?:ادت|ادي|دفعت|دفع)\b|"
               r"^(?:ما|ماذا|ما الذي) (?:ادي|ادت|دفع|دفعت)\b|"
               r"^ما (?:هي )?(?:اسباب|الاسباب|العوامل)\b|"
               r"\b(?:led to|caused|reasons? (?:for|why|behind)|causes? of)\b)"),
    ("definition", r"^(?:ما (?:هو|هي)\b|ما معني\b|ما تعريف\b|عرف\b|what (?:is|are)\b|define\b|"
                   r"what does .* (?:mean|stand for))"),
    ("causal", r"^(?:لماذا|لم\s|ما (?:سبب|السبب)|why\b|what caused\b)|\breason\b"),
    ("quantity", r"^(?:كم\b|ما عدد\b|how (?:many|much|old|often|long)\b)"),
    ("time", r"^(?:متي\b|في اي (?:عام|سنه|يوم)|when\b|what year\b)"),
    ("location", r"^(?:اين\b|where\b)"),
    ("process", r"^(?:كيف\b|how\b|بماذا\b|بم\b)"),
    ("yes_no", r"^(?:هل\b|(?:is|are|was|were|does|do|did|can)\b)"),
    ("person", r"^(?:من\b|who\b)"),
)  # fmt: skip


def _surface_forms(token: str) -> set[str]:
    """The token with fused conjunction/preposition/article variants (no stemming)."""
    forms = {token.replace("ة", "ه").replace("ى", "ي")}
    token = next(iter(forms))
    if len(token) > 3 and token[0] in "وف":
        forms.add(token[1:])
    for form in list(forms):
        if len(form) > 3 and form[0] in "بلك":
            forms.add(form[1:])
        if form.startswith("لل") and len(form) > 3:
            forms.add("ال" + form[2:])
    return forms


def _is_frame(token: str) -> bool:
    return any(
        form in QUESTION_WORDS or form in FRAME_WORDS or form in FUNCTION_WORDS
        for form in _surface_forms(token)
    )


def analyze_question(query: str) -> QuestionFrame:
    normalized = normalize_for_search(query).strip(" ؟?.!")
    kind = "factual"
    folded = normalized.replace("ة", "ه").replace("ى", "ي")
    for name, pattern in _KIND_PATTERNS:
        if re.search(pattern, folded):
            kind = name
            break
    tokens = [
        token for token in _TOKEN.findall(normalized) if len(token) >= 2 and not _is_frame(token)
    ]
    expects_person = kind in {"person", "entity_description"} and folded.startswith(("من", "who"))
    return QuestionFrame(query, normalized, kind, tuple(tokens), expects_person)
