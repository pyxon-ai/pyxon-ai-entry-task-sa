from __future__ import annotations

import math
import re
from collections import Counter

from .arabic import detect_language, normalize_for_display, normalize_for_search, strip_diacritics
from .models import ChunkStrategy, DocumentAnalysis, ParsedDocument
from .structure import FRONT_MATTER_KINDS, HEADING_KINDS, MARGINAL_KINDS, NON_CONTENT_KINDS

_LAYOUT_KINDS = (
    FRONT_MATTER_KINDS
    | MARGINAL_KINDS
    | HEADING_KINDS
    | {
        "chapter_subtitle",
        "body_paragraph",
        "dialogue",
        "caption",
    }
)

_TOKEN = re.compile(r"[A-Za-z0-9_\u0621-\u064A]{2,}", re.UNICODE)
_HEADING = re.compile(
    r"^(?:\d+(?:\.\d+)*|chapter\b|section\b|الفصل\b|الباب\b|المقدمة\b|الخاتمة\b)",
    re.I,
)
_SECTION_NAME = re.compile(
    r"(?:abstract|introduction|background|related work|methods?|methodology|materials and methods"
    r"|results|discussion|conclusions?|references|summary|overview|appendix|acknowledg(?:e)?ments"
    r"|installation|configuration|usage|troubleshooting|limitations|future work"
    r"|الملخص|ملخص|المقدمة|مقدمة|تمهيد|الخلاصة|خلاصة|الخاتمة|خاتمة|النتائج|المناقشة|المراجع"
    r"|المنهجية|التوصيات|الاستنتاجات|الملاحق)",
    re.I,
)
_SPEAKER_LABEL = re.compile(r"^[\u0621-\u064A][\u0621-\u064A\s]{0,24}[:：]\s*$")
_STRUCTURAL_TERMS = {
    "chapter",
    "section",
    "introduction",
    "contents",
    "الفصل",
    "الباب",
    "المقدمة",
    "مقدمة",
    "المحتويات",
    "المحتوي",
    "الاول",
    "الثاني",
    "الثالث",
    "الرابع",
    "القصة",
    "القصه",
    "قصة",
    "كلمات",
}
_STOP = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "does",
    "for",
    "in",
    "is",
    "it",
    "not",
    "of",
    "on",
    "or",
    "the",
    "to",
    "was",
    "were",
    "this",
    "that",
    "with",
    "from",
    "have",
    "will",
    "into",
    "على",
    "الى",
    "إلى",
    "في",
    "من",
    "عن",
    "هذا",
    "هذه",
    "التي",
    "الذي",
    "كان",
    "تكون",
    "وهو",
    "وهي",
    "ولكن",
    "وما",
    "اما",
    "ان",
    "لم",
    "لن",
    "قد",
    "كل",
    "ثم",
    "او",
    "فقد",
    "لقد",
    "ذلك",
    "تلك",
    "هناك",
    "هنا",
    "بعد",
    "قبل",
    "عند",
    "بين",
    "فيما",
    "كلا",
    "الي",
    "علي",
    "يا",
    "جميع",
    "مرحبا",
    "الان",
    "اذا",
    "اذ",
    "لان",
    "كما",
    "حتي",
    "حيث",
    "كيف",
    "لماذا",
    "ماذا",
    "هل",
    "نعم",
    "لست",
    "ليس",
    "كانت",
    "كانوا",
    "يكون",
    "نحن",
    "انت",
    "انا",
    "هم",
    "وقد",
    "ولا",
    "احد",
    "عليك",
    "اظن",
    "فيه",
    "نفسك",
    "نفسي",
    "الا",
    "فان",
    "الاتعلم",
    "خبر",
    "قال",
    "قالت",
    "يقول",
    "وقالت",
    "وقال",
    "ولم",
    "فلم",
    "منه",
    "منها",
    "ما",
    "ها",
    "له",
    "لها",
    "لهم",
    "شد",
    "ايها",
    "قلت",
    "فقلت",
    "مره",
    "اخري",
    "منذ",
    "اليوم",
    "لا",
    "إنني",
    "أني",
    "لما",
    "لك",
    "لي",
    "آه",
    "صباح",
    "الخير",
    "مع",
    "عام",
    "فيها",
    "فيهم",
    "فيهما",
    "عليه",
    "عليها",
    "إليه",
    "اليه",
    "إليها",
    "اليها",
    "عنه",
    "عنها",
    "به",
    "بها",
    "عاد",
    "عادت",
    "يرد",
    "ترد",
    "اخشى",
    "يخشى",
    "فرحان",
    # Adverbs, discourse particles and interrogatives: never topics on their own.
    "أي",
    "أيضا",
    "أيضًا",
    "هكذا",
    "جدا",
    "جدًا",
    "كذلك",
    "عندما",
    "عندئذ",
    "حينئذ",
    "حينما",
    "بينما",
    "ربما",
    "مرة",
    "أخرى",
    "صاح",
    "صرخ",
}
# Kunya particles inflect for case (أبو / أبا / أبي); entity keys use one form.
_KUNYA = re.compile(r"^(?:ابو|ابا|ابي)\s")
_METADATA_LINE = re.compile(
    r"(?:حقوق\s+النشر|مؤسسة\s+|دار\s+النشر|رقم\s+الايداع|ردمك|isbn|"
    r"^(?:تأليف|تاليف|المؤلف|ترجمة|الطبعة)\b)",
    re.I,
)
_NORMALIZED_STOP = {normalize_for_search(item) for item in _STOP}


_SPEAKER = re.compile(r"^([^:：«»()]{2,30}?)\s*[:：]")
# Narrative subject of a speech verb: «فقال له الذئب», «فصاح الأرنب». Definite nouns
# only, so adverbs («قال ساخرا») and prepositions («قال في نفسه») are not captured.
_SPEECH_SUBJECT = re.compile(
    r"(?:^|\s)[وف]?(?:قال|قالت|صاح|صاحت|صرخ|صرخت|اجاب|اجابت|سال|سالت|هتف|هتفت|رد|ردت)"
    r"(?:\s+(?:له|لها|لهم|لهما))?\s+(ال[ء-ي]{2,})"
)
_POSSESSIVE = ("هما", "هم", "هن", "ها", "نا", "ه", "ك", "ي")
_IMPERFECT_WITH_OBJECT = re.compile(r"^[يتن][ء-ي]{2,}(?:ه|ها|هم|هما|ني|ك)$")
_PREPOSITION_ARTICLE = ("بال", "لل", "كال", "وال", "فال")


def _canonical_word(token: str, vocabulary) -> str:
    """Fold an attached possessive onto a noun the document also uses bare.

    «حديقته» -> «حديقة» only when «حديقة» occurs in the document; a word is never
    shortened blindly, so «عيناه» or «أخيه» stay as they are without evidence.
    """
    for suffix in _POSSESSIVE:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            base = token[: -len(suffix)]
            for candidate in (base[:-1] + "ة", base[:-1] + "ه", base, "ال" + base):
                if candidate != token and vocabulary.get(candidate, 0) > 0:
                    return candidate
    return token


def _clitic_led(token: str, vocabulary) -> bool:
    """«فصاح», «وهكذا», «وابنها»: a conjunction fused to a word the text uses alone."""
    return (
        len(token) > 3
        and token[0] in "وف"
        and (vocabulary.get(token[1:], 0) > 0 or token[1:] in _NORMALIZED_STOP)
    )


def _noun_phrase(first: str, second: str, vocabulary) -> bool:
    """Accept bigrams shaped like Arabic noun phrases (idafa or noun + adjective)."""
    if not all("ء" <= char <= "ي" for char in first + second):
        return True  # non-Arabic phrases keep the language-neutral rules
    if _clitic_led(first, vocabulary) or _clitic_led(second, vocabulary):
        return False
    if second.startswith("و") and len(second) > 4:
        return False  # «الغزلان وابنها»: a coordination, not one noun phrase
    if _IMPERFECT_WITH_OBJECT.match(first) and not first.startswith("ال"):
        return False
    if second.startswith(_PREPOSITION_ARTICLE):
        return False
    return True


_QUOTED = re.compile(r"«([^«»\n]{2,30})»")


class ContentAnalyzer:
    _NON_BODY_KINDS = set(NON_CONTENT_KINDS)

    @staticmethod
    def named_entities(document: ParsedDocument, limit: int = 12) -> tuple[str, ...]:
        """Names grounded in the layout: dialogue speaker labels and «quoted» names.

        Kept apart from keywords: an entity is who/what the text names, a
        keyword is a repeated content term. Only candidates seen at least
        twice are returned; the most frequent undiacritized surface form wins.
        """
        counts: Counter[str] = Counter()
        surfaces: dict[str, Counter[str]] = {}
        for block in document.blocks:
            if block.kind in ContentAnalyzer._NON_BODY_KINDS or block.kind in HEADING_KINDS:
                continue
            text = strip_diacritics(normalize_for_display(block.text))
            found: list[str] = []
            surface_by_key = {normalize_for_search(word): word for word in _TOKEN.findall(text)}
            for subject in _SPEECH_SUBJECT.findall(normalize_for_search(text)):
                found.append(surface_by_key.get(subject, subject))
            if block.kind == "dialogue":
                match = _SPEAKER.match(text)
                if match and len(match.group(1).split()) <= 3:
                    found.append(match.group(1).strip())
            found.extend(name.strip() for name in _QUOTED.findall(text) if len(name.split()) <= 3)
            for name in found:
                key = _KUNYA.sub("ابو ", normalize_for_search(name))
                if key.startswith("ال") and len(key) > 4:
                    key = key[2:]
                if key and not ContentAnalyzer._is_stop(key):
                    counts[key] += 1
                    surfaces.setdefault(key, Counter())[name] += 1
        return tuple(
            surfaces[key].most_common(1)[0][0] for key, count in counts.most_common() if count >= 2
        )[:limit]

    def analyze(self, document: ParsedDocument) -> DocumentAnalysis:
        content_blocks = [
            block
            for block in document.blocks
            if block.kind not in self._NON_BODY_KINDS
            and not block.metadata.get("quality_unresolved", False)
        ] or document.blocks
        lengths = [len(block.text) for block in content_blocks]
        mean = sum(lengths) / len(lengths)
        variance = sum((length - mean) ** 2 for length in lengths) / len(lengths)
        coefficient = math.sqrt(variance) / mean if mean else 0.0
        headings = sum(
            1
            for block in document.blocks
            if block.kind in HEADING_KINDS
            or (block.kind not in _LAYOUT_KINDS and self._is_heading(block.text, block.kind))
        )

        reasons: list[str] = []
        dynamic_score = 0
        if headings >= 2:
            dynamic_score += 2
            reasons.append(f"detected {headings} structural headings")
        if coefficient >= 0.9:
            dynamic_score += 1
            reasons.append(f"high paragraph-length variation ({coefficient:.2f})")
        if any(block.kind == "table" for block in document.blocks):
            dynamic_score += 1
            reasons.append("mixed narrative and tabular content")
        if len(document.blocks) >= 20:
            dynamic_score += 1
            reasons.append("long multi-block document")
        strategy = ChunkStrategy.DYNAMIC if dynamic_score >= 2 else ChunkStrategy.FIXED
        if not reasons:
            reasons.append("uniform structure and paragraph lengths")

        entities = self.named_entities(document)
        concepts = self._key_concepts(document, exclude=entities)
        content_text = "\n\n".join(block.text for block in content_blocks)
        return DocumentAnalysis(
            strategy=strategy,
            language=detect_language(content_text),
            reasons=tuple(reasons),
            paragraph_count=len(document.blocks),
            heading_count=headings,
            length_variation=coefficient,
            key_concepts=concepts,
            named_entities=entities,
        )

    @staticmethod
    def _key_concepts(
        document: ParsedDocument, limit: int = 8, exclude: tuple[str, ...] = ()
    ) -> tuple[str, ...]:
        """Repeated keyphrases (keywords, not semantic concepts) from body text.

        Headings, front matter, margins and named entities are excluded so the
        list reflects content terms only.
        """
        excluded_words = {word for name in exclude for word in normalize_for_search(name).split()}
        phrases: Counter[str] = Counter()
        words: Counter[str] = Counter()
        vocabulary: Counter[str] = Counter()
        surface_forms: dict[str, str] = {}
        valid_blocks = [
            block
            for block in document.blocks
            if block.kind not in ContentAnalyzer._NON_BODY_KINDS
            and block.kind not in HEADING_KINDS
            and not block.metadata.get("quality_unresolved", False)
        ]
        arabic_document = detect_language("\n".join(block.text for block in valid_blocks)) == "ar"

        for block in valid_blocks:
            # Lines are independent linguistic units. This also lets us omit
            # explicit publisher/edition lines without discarding a body page.
            skip_next_credit = False
            for segment in block.text.splitlines() or [block.text]:
                normalized_segment = normalize_for_search(segment)
                credit_heading = bool(
                    re.match(r"^(?:تأليف|تاليف|المؤلف|ترجمة)\b", normalized_segment)
                )
                if skip_next_credit or _METADATA_LINE.search(normalized_segment):
                    skip_next_credit = credit_heading
                    continue
                skip_next_credit = credit_heading
                tokens = _TOKEN.findall(normalized_segment)
                vocabulary.update(tokens)
                surface_tokens = _TOKEN.findall(strip_diacritics(normalize_for_display(segment)))
                for surface in surface_tokens:
                    normalized_surface = normalize_for_search(surface)
                    if normalized_surface:
                        surface_forms.setdefault(normalized_surface, surface)
                if arabic_document:
                    tokens = [
                        token for token in tokens if all("ء" <= char <= "ي" for char in token)
                    ]
                if block.kind == "dialogue":
                    speaker = _SPEAKER.match(strip_diacritics(normalize_for_display(segment)))
                    if speaker:
                        tokens = tokens[len(normalize_for_search(speaker.group(1)).split()) :]
                # Preserve original adjacency. A stopword is a phrase boundary,
                # never a token to delete before creating n-grams.
                content_mask = [
                    not ContentAnalyzer._is_stop(token)
                    and token not in excluded_words
                    and token not in _STRUCTURAL_TERMS
                    for token in tokens
                ]
                words.update(
                    token for token, keep in zip(tokens, content_mask, strict=True) if keep
                )
                for index in range(len(tokens) - 1):
                    if content_mask[index] and content_mask[index + 1]:
                        phrases[f"{tokens[index]} {tokens[index + 1]}"] += 1

        # Repetition is a useful, deterministic proxy for document-level
        # importance. Phrases preserve context and avoid a bag of stray words.
        minimum_repetitions = 3 if len(document.blocks) >= 20 else 2
        ranked_phrases = [
            phrase
            for phrase, count in phrases.most_common()
            if count >= minimum_repetitions
            and not any(term in _STRUCTURAL_TERMS for term in phrase.split())
            and _noun_phrase(*phrase.split(), vocabulary)
        ]
        # Possessive and conjunction variants count towards one canonical word.
        folded: Counter[str] = Counter()
        for word, count in words.items():
            if _clitic_led(word, vocabulary):
                word = word[1:]
            folded[_canonical_word(word, vocabulary)] += count
        words = Counter(
            {
                word: count
                for word, count in folded.items()
                if not ContentAnalyzer._is_stop(word) and word not in excluded_words
            }
        )
        selected: list[str] = []
        for phrase in ranked_phrases:
            phrase_words = set(phrase.split())
            if any(
                len(phrase_words & set(normalize_for_search(existing).split()))
                / len(phrase_words | set(normalize_for_search(existing).split()))
                >= 0.6
                for existing in selected
            ):
                continue
            selected.append(" ".join(surface_forms.get(word, word) for word in phrase.split()))
            if len(selected) == limit:
                break
        covered_words = {
            normalize_for_search(word) for phrase in selected for word in phrase.split()
        }
        if len(selected) < limit:
            selected.extend(
                surface_forms.get(word, word)
                for word, count in words.most_common()
                if count >= minimum_repetitions
                and word not in covered_words
                and all(word not in normalize_for_search(item).split() for item in selected)
                and word not in _STRUCTURAL_TERMS
            )
        return tuple(selected[:limit])

    @staticmethod
    def _is_heading(text: str, kind: str) -> bool:
        """Heading heuristic for plain-text paragraphs (TXT/DOC and untyped DOCX blocks).

        Layout-classified PDF blocks never reach this function. Rules: numbered or
        chapter-word lines (matched on undiacritized text, so «الْفَصْلُ» counts),
        conventional section names (Abstract, Methods, المقدمة ...), all-caps lines,
        and short Title Case lines without sentence punctuation.
        """
        if kind == "heading":
            return True
        compact = text.strip()
        if _SPEAKER_LABEL.fullmatch(compact) or "\n" in compact or len(compact) > 100:
            return False
        plain = strip_diacritics(compact)
        if _HEADING.match(plain) or _SECTION_NAME.fullmatch(plain.rstrip(" :")):
            return True
        if compact.isupper() and any(char.isalpha() for char in compact):
            return True
        words = plain.split()
        if (
            2 <= len(words) <= 12
            and not compact.endswith((".", "!", "?", "؟", "،", ",", ";", "؛", ":"))
            and "|" not in compact
            and all(word[0].isascii() for word in words)
        ):
            minor = {
                "a",
                "an",
                "and",
                "at",
                "by",
                "for",
                "in",
                "of",
                "on",
                "or",
                "the",
                "to",
                "with",
            }
            return all(word[0].isupper() or word.lower() in minor for word in words)
        return False

    @staticmethod
    def _is_stop(token: str) -> bool:
        normalized = normalize_for_search(token)
        if normalized in _NORMALIZED_STOP:
            return True
        if (
            len(normalized) > 2
            and normalized[0] in {"و", "ف"}
            and normalized[1:] in _NORMALIZED_STOP
        ):
            return True
        return False
