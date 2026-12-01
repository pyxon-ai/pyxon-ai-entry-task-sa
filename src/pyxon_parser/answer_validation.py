"""Answer relevance validation, separate from retrieval similarity.

A sentence can *mention* an entity, *describe* it, or *answer* the question.
Only the last is an answer. These checks are deterministic and language-aware
(Arabic and English); they never look up expected answers.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .arabic import normalize_for_search

_TOKEN = re.compile(r"[A-Za-z0-9_ء-يکھہی]+")
_DIGIT = re.compile(r"[0-9٠-٩۰-۹]")
_NUMBER_WORDS = re.compile(
    r"\b(?:واحد|واحده|اثنان|اثنين|ثلاث\w*|اربع\w*|خمس\w*|ست\w*|سبع\w*|ثمان\w*|تسع\w*|عشر\w*|"
    r"مئه|مايه|الف|مليون|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"\w+teen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|dozen|hundred|thousand)\b"
)
_COPULA_AR = {"هو", "هي", "وهو", "وهي", "هم", "هما", "كان", "كانت", "يعد", "تعد", "يعتبر",
              "تعتبر", "يسمي",
              "تسمي", "يدعي", "تدعي", "اسمه", "اسمها", "يعرف", "تعرف"}  # fmt: skip
_COPULA_EN = {"is", "was", "are", "were", "means", "refers", "denotes", "stands"}
_ARTICLE_EN = {"a", "an", "the", "one"}
_CAUSAL = re.compile(
    r"(?:\bلان\w*|\bبسبب\b|\bنتيجه\b|\bلذلك\b|\bلهذا\b|\bكي\b|\bلكي\b|\bحتي لا\b|\bمن اجل\b|"
    r"\bبغيه\b|\bبهدف\b|\bلاجل\b|\bذلك ان\b|\bbecause\b|\bdue to\b|\bso that\b|"
    r"\bin order to\b|\bas a result\b|\bsince\b|\btherefore\b)"
)
# Arabic purpose clause "لـ + imperfect verb" (ليأكل، لينتقم، لتحرقني). "لل + noun"
# is excluded: it is usually a preposition with a definite noun («للذئب»).
_PURPOSE_TOKEN = re.compile(r"^ل[يتن][ء-ي]{3,}$")
_NOT_PURPOSE = {"لنفسه", "لنفسها", "لنفسي", "ليلا", "ليلة", "ليله", "لتلك"}
_PROCESS = re.compile(
    r"(?:\bب\w{3,}|\bعن طريق\b|\bبواسطه\b|\bمن خلال\b|\bثم\b|\bفعرف\b|\bف\w{3,}|\bعندما\b|"
    r"\bحين\w*\b|\bبعد ان\b|\bلجا\b|\bحيله\b|\bby\b|\bthrough\b|\busing\b|\bthen\b|\bafter\b)"
)
_PLACE = re.compile(r"(?:\sفي\s|\bيقع\b|\bتقع\b|\bمدينه\b|\bبلد\b|\bin\b|\bat\b|\blocated\b)")
_TIME = re.compile(r"(?:\bعام\b|\bسنه\b|\bيوم\b|\bشهر\b|\bقرن\b|\byear\b|\bday\b|\bcentury\b)")
_NEGATED_STATEMENT = re.compile(
    r"(?:لا\s+(?:يذكر|تذكر|يوضح|يتضمن)|لم\s+(?:يذكر|تذكر)|غير\s+مذكور|"
    r"does\s+not\s+(?:state|mention|include)|not\s+stated)"
)


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(normalize_for_search(text))


@dataclass(frozen=True)
class Verdict:
    entity_match: bool | None
    attribute_match: bool | None
    type_match: bool
    describes_entity: bool
    synthesis_required: bool
    reason: str

    @property
    def direct_answer(self) -> bool:
        return (
            self.entity_match is not False
            and self.attribute_match is not False
            and self.type_match
            and not self.synthesis_required
        )

    def as_dict(self) -> dict:
        return {**asdict(self), "direct_answer": self.direct_answer}


_RELATIVE = {"الذي", "التي", "الذين", "اللذان", "اللتان", "who", "which", "that"}
_PREPOSITIONAL = {"عليه", "اليه", "منه", "فيه", "عنه", "لديه", "عليها", "اليها", "منها", "فيها",
                  "عنها", "لديها", "بيده", "بيديه", "نفسه", "نفسها"}  # fmt: skip


def description_strength(token_list: list[str], focus_index: set[int], stem) -> str | None:
    """How a sentence characterises the focus entity.

    ``"definition"``: an explicit predication about the entity — «X هو/هي/كان
    + predicate», «هو X», «X is a ...», «called X».  A cleft such as «X هو الذي
    فعل» identifies who performed an act; it does not say who X is, so it only
    counts as ``"attribute"``.
    ``"attribute"``: an attributive adjective after a definite noun («الأرنب
    الذكي»), an apposition with a possessed relational noun («جاره الأرنب»), or
    a relative clause about the entity («X الذي ...»).
    ``None``: the sentence only mentions the entity.
    """
    n = len(token_list)
    best: str | None = None
    for i in sorted(focus_index):
        nxt = token_list[i + 1] if i + 1 < n else ""
        nxt2 = token_list[i + 2] if i + 2 < n else ""
        prev = token_list[i - 1] if i > 0 else ""
        prev2 = token_list[i - 2] if i > 1 else ""
        word = token_list[i]
        if nxt in _COPULA_AR:
            # «وهو + preposition» is a circumstantial clause («وهو بملابس النجارين»).
            circumstantial = nxt in {"وهو", "وهي"} and not nxt2.startswith("ال")
            if nxt2 in _RELATIVE or not nxt2 or circumstantial:
                best = best or "attribute"
                continue
            return "definition"
        if prev in {"هو", "هي"} and prev2 not in _RELATIVE:
            return "definition"
        if nxt in _COPULA_EN and nxt2 in _ARTICLE_EN:
            return "definition"
        if prev in {"called", "named", "يدعي", "يسمي", "اسمه", "اسمها", "لقب"}:
            return "definition"
        if nxt in _RELATIVE:
            best = best or "attribute"
            continue
        if (
            word.startswith("ال")
            and nxt.startswith("ال")
            and len(nxt) > 4
            and stem(nxt) != stem(word)
            and nxt not in _RELATIVE
        ):
            best = best or "attribute"
            continue
        if (
            prev
            and len(prev) >= 4
            and re.search(r"(?:ه|ها|هم|ي)$", prev)
            and not prev.startswith(("ف", "و", "ل", "ب"))
            and prev not in _PREPOSITIONAL
        ):
            best = best or "attribute"
    return best


def describes(token_list: list[str], focus_index: set[int], stem) -> bool:
    return description_strength(token_list, focus_index, stem) is not None


def has_type_evidence(
    kind: str, normalized: str, token_list: list[str], exclude: frozenset[str] = frozenset()
) -> bool:
    if kind == "quantity":
        return bool(_DIGIT.search(normalized) or _NUMBER_WORDS.search(normalized))
    if kind == "causal":
        return bool(_CAUSAL.search(normalized)) or any(
            _PURPOSE_TOKEN.match(token) and token not in exclude and token not in _NOT_PURPOSE
            for token in token_list
        )
    if kind == "process":
        return bool(_PROCESS.search(normalized))
    if kind in {"location", "birthplace"}:
        return bool(_PLACE.search(f" {normalized} "))
    if kind == "time":
        return bool(_DIGIT.search(normalized) or _TIME.search(normalized))
    if kind == "origin":
        return bool(re.search(r"(?:\sمن\s|\bfrom\b)", f" {normalized} "))
    return True


def negated_statement(text: str) -> bool:
    return bool(_NEGATED_STATEMENT.search(normalize_for_search(text)))
