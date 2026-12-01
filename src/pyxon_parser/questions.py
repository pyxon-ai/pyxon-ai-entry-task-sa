from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from .arabic import normalize_for_display, normalize_for_search, strip_diacritics

_SENTENCE = re.compile(r"[^.!؟\n]{18,500}[.!؟]?", re.UNICODE)
_BAD_CANDIDATE = re.compile(r"^(?:لا|لم|لن|قد|كان|كانت|قال|قالت|عاد|عادت)\b")
_SECTION_NUMBER = re.compile(r"^\s*[(\[]?\s*[\d٠-٩]+\s*[)\].:-]?\s*")
_ARABIC_WORD = re.compile(r"^[ء-ي]+$")
_PURPOSE_VERB = re.compile(r"^ل[يتن][ء-ي]{3,}$")
_NOT_VERBS = {"في", "من", "علي", "الي", "عن", "ثم", "قد", "لقد", "بعد", "قبل", "حين", "حتي"}
_SPEECH = r"(?:قال|قالت|صاح|صاحت|صرخ|صرخت|اجاب|اجابت|سال|سالت|هتف|هتفت)"


def _is_character(entity: str, passages: list[tuple[str, int | None]]) -> bool:
    """A speaker in the text: a dialogue label («الأرنب:») or a speech-verb subject."""
    key = re.escape(normalize_for_search(entity))
    pattern = re.compile(
        rf"(?:^|\n)\s*{key}\s*[:：]|(?:^|\s)[وف]?{_SPEECH}(?:\s+(?:له|لها|لهم))?\s+{key}\b"
    )
    return any(pattern.search(normalize_for_search(text)) for text, _ in passages)


def _purpose_questions(sentences, entity_keys: set[str]):
    """«عاد الذئب إلى حديقته ليتعهد...» -> «لماذا عاد الذئب إلى حديقته؟».

    Built only from an explicit purpose clause (لـ + imperfect verb) whose subject
    is a known entity, so the question is answerable from that very sentence.
    """
    for sentence, page, _ in sentences:
        words = strip_diacritics(sentence).split()
        bare = [normalize_for_search(word.strip("،,؛")) for word in words]
        for index, token in enumerate(bare):
            if not _PURPOSE_VERB.match(token) or index < 2:
                continue
            for start in range(max(0, index - 7), index - 1):
                verb = (
                    bare[start][1:]
                    if bare[start][:1] in "وف" and len(bare[start]) > 3
                    else bare[start]
                )
                subject = bare[start + 1]
                clause = words[start:index]
                if (
                    subject in entity_keys
                    and 3 <= len(verb) <= 4
                    and not verb.startswith("ال")
                    and verb not in _NOT_VERBS
                    and not any(word.endswith(("،", ",", "؛")) for word in clause[:-1])
                ):
                    clause = [word.strip("،,؛") for word in clause]
                    if clause[0][:1] in "وف" and len(clause[0]) > 3:
                        clause[0] = clause[0][1:]
                    yield f"لماذا {' '.join(clause)}؟", sentence, page
                    break


@dataclass(frozen=True)
class SuggestedQuestion:
    text: str
    evidence: str
    page: int | None = None
    kind: str = "entity"


def _headings(passages: list[tuple[str, int | None]]) -> list[tuple[str, int | None]]:
    """Section headings shaped as noun phrases: «نجاة الأرنب», «حيلة الأرنب».

    A heading is a short standalone line without sentence punctuation. Lines that
    repeat across pages are running headers (the title), not sections. Only
    idafa-shaped headings (indefinite noun + definite noun) are kept, because
    clause headings («الأرنب يقع في الفخ») cannot be turned into a question
    without conjugating a verb.
    """
    lines: list[tuple[str, int | None]] = []
    for passage, page in passages:
        for line in normalize_for_display(passage).splitlines():
            bare = _SECTION_NUMBER.sub("", strip_diacritics(line)).strip()
            if 2 <= len(bare.split()) <= 4 and not re.search(r"[.!?؟:،,«»\"]", bare):
                lines.append((bare, page))
    counts = Counter(normalize_for_search(text) for text, _ in lines)
    output = []
    for text, page in lines:
        words = text.split()
        if counts[normalize_for_search(text)] > 1:
            continue
        if not all(_ARABIC_WORD.match(word) for word in words):
            continue
        if words[0].startswith("ال") or not words[1].startswith("ال"):
            continue
        output.append((text, page))
    return output


def _character_question(entity: str) -> str:
    pronoun = "هي" if strip_diacritics(entity).endswith(("ة", "اء")) else "هو"
    return f"من {pronoun} {entity} في القصة؟"


def generate_suggested_questions(
    passages: list[tuple[str, int | None]],
    *,
    entities: tuple[str, ...] = (),
    keyphrases: tuple[str, ...] = (),
    limit: int = 5,
    document_type: str | None = None,
    validator: Callable[[str], bool] | None = None,
) -> tuple[SuggestedQuestion, ...]:
    """Generate evidence-backed Arabic questions suited to the document genre.

    Every candidate is tied to a source sentence or section heading. When a
    ``validator`` is given (the app passes the active answerer), a question is
    kept only if the current mode can actually answer it, so local mode never
    suggests a question that needs generative synthesis.
    """
    sentences: list[tuple[str, int | None, str]] = []
    for passage, page in passages:
        for match in _SENTENCE.finditer(normalize_for_display(passage)):
            sentence = match.group(0).strip(" \n\t-–—")
            if sentence:
                sentences.append((sentence, page, normalize_for_search(sentence)))
    literary = document_type == "literary_story"
    scope = "في القصة" if literary else "في المستند"

    candidates: list[SuggestedQuestion] = []

    def support_for(key: str) -> tuple[str, int | None, str] | None:
        return next((item for item in sentences if key in item[2]), None)

    if literary:
        for entity in entities[:6]:
            support = support_for(normalize_for_search(entity))
            if support and _is_character(entity, passages):
                candidates.append(
                    SuggestedQuestion(
                        _character_question(entity), support[0], support[1], "character"
                    )
                )
    entity_keys = {normalize_for_search(entity) for entity in entities}
    for question, evidence, page in _purpose_questions(sentences, entity_keys):
        candidates.append(SuggestedQuestion(question, evidence, page, "causal"))
    if literary:
        for heading, page in _headings(passages):
            candidates.append(
                SuggestedQuestion(f"ماذا ورد عن {heading} {scope}؟", heading, page, "section")
            )

    for entity in entities:
        key = normalize_for_search(entity)
        if len(key) < 3 or len(key.split()) > 4:
            continue
        support = support_for(key)
        if support:
            candidates.append(
                SuggestedQuestion(f"ماذا ورد عن {entity} {scope}؟", support[0], support[1])
            )

    for phrase in keyphrases:
        key = normalize_for_search(phrase)
        if len(key) < 3 or len(key.split()) > 4:
            continue
        support = next(
            (
                item
                for item in sentences
                if key in item[2]
                and re.search(
                    rf"(?:{re.escape(key)}\s+(?:هو|هي)|(?:هو|هي)\s+{re.escape(key)})",
                    item[2],
                )
            ),
            None,
        )
        if support:
            candidates.append(
                SuggestedQuestion(
                    f"ما المقصود بـ{phrase} كما ورد {scope}؟", support[0], support[1], "definition"
                )
            )

    output: list[SuggestedQuestion] = []
    seen: set[str] = set()
    checked = 0
    for candidate in candidates:
        normalized = normalize_for_search(candidate.text)
        if (
            not 10 <= len(candidate.text) <= 140
            or normalized in seen
            or _BAD_CANDIDATE.match(normalized)
            or not candidate.evidence.strip()
        ):
            continue
        seen.add(normalized)
        if validator is not None:
            checked += 1
            if checked > limit * 4 or not validator(candidate.text):
                continue
        output.append(candidate)
        if len(output) >= limit:
            break
    return tuple(output)
