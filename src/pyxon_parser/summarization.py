from __future__ import annotations

import math
import re
from collections import Counter

from .arabic import normalize_for_display, normalize_for_search, strip_diacritics
from .models import AnswerStatus, GeneratedAnswer, RetrievalResult
from .structure import NON_CONTENT_KINDS

_SENTENCE = re.compile(r"(?<=[.!؟؛])\s+|\n+")
_TOKEN = re.compile(r"[A-Za-z\u0621-\u064A]{2,}")
_BOILERPLATE = re.compile(
    r"(?:حقوق\s+(?:الطبع|النشر)|جميع\s+الحقوق|ردمك|isbn|الطبعة\s+ال(?:أولى|اولى)|"
    r"دار\s+النشر|لا\s+يجوز\s+إعادة)",
    re.I,
)
_DIALOGUE_FRAGMENT = re.compile(
    r"^(?:قال|قالت|قلت|أجاب|أجابت|سأل|سألت|هتف|صاح|[ء-ي]{2,25}\s*[:：])",
    re.I,
)
_STOP = {
    "هذا",
    "هذه",
    "ذلك",
    "التي",
    "الذي",
    "كان",
    "كانت",
    "في",
    "من",
    "على",
    "الى",
    "عن",
    "ثم",
    "وقد",
    "the",
    "and",
    "from",
    "with",
}


class LocalExtractiveSummarizer:
    """Section-aware extractive summary with coverage and redundancy control."""

    def summarize(self, sources: list[RetrievalResult], max_sentences: int = 7) -> GeneratedAnswer:
        excluded = set(NON_CONTENT_KINDS) | {
            "chapter_heading",
            "section_heading",
            "chapter_subtitle",
        }
        candidates: list[tuple[int, int, str, set[str], tuple[int, ...]]] = []
        frequencies: Counter[str] = Counter()
        for source_index, source in enumerate(sources, 1):
            kinds = set(source.metadata.get("block_kinds", ()))
            if source.metadata.get("content_role") == "front_matter" or (
                kinds and kinds <= excluded
            ):
                continue
            pages = tuple(int(page) for page in source.metadata.get("source_pages", ()) if page)
            for sentence_index, sentence in enumerate(_SENTENCE.split(source.text)):
                clean = normalize_for_display(sentence).strip(" -–—")
                if (
                    _BOILERPLATE.search(clean)
                    or _DIALOGUE_FRAGMENT.search(strip_diacritics(clean))
                    or clean.endswith(("?", "؟"))
                    or not clean.endswith((".", "!", "؟", "؛"))
                ):
                    continue
                tokens = {
                    token
                    for token in _TOKEN.findall(normalize_for_search(clean))
                    if token not in _STOP
                }
                if 35 <= len(clean) <= 360 and len(tokens) >= 4:
                    candidates.append((source_index, sentence_index, clean, tokens, pages))
                    frequencies.update(tokens)
        if not candidates:
            return GeneratedAnswer(
                "لم أجد نصًا صالحًا يكفي لإنشاء ملخص استخراجي.",
                (),
                "local-extractive-summary",
                False,
                status=AnswerStatus.NOT_FOUND_IN_DOCUMENT,
                intent="document_summary",
            )

        segment_size = max(1, math.ceil(len(sources) / max_sentences))
        ranked = sorted(
            candidates,
            key=lambda item: (
                (item[0] - 1) // segment_size,
                -sum(frequencies[token] for token in item[3]) / math.sqrt(len(item[3])),
            ),
        )
        selected: list[tuple[int, int, str, set[str], tuple[int, ...]]] = []
        covered_segments: set[int] = set()
        for candidate in ranked:
            segment = (candidate[0] - 1) // segment_size
            redundancy = max(
                (
                    len(candidate[3] & previous[3]) / len(candidate[3] | previous[3])
                    for previous in selected
                ),
                default=0.0,
            )
            if redundancy >= 0.72:
                continue
            if segment in covered_segments and len(covered_segments) < min(
                max_sentences, len(sources)
            ):
                continue
            selected.append(candidate)
            covered_segments.add(segment)
            if len(selected) >= max_sentences:
                break
        if len(selected) < min(3, len(candidates)):
            for candidate in ranked:
                if candidate in selected:
                    continue
                selected.append(candidate)
                if len(selected) >= min(max_sentences, len(candidates)):
                    break
        selected.sort(key=lambda item: (item[0], item[1]))
        citations = tuple(dict.fromkeys(item[0] for item in selected))
        text = "ملخص استخراجي:\n" + "\n".join(
            f"• {item[2]}"
            + (f" — ص {item[4][0]}" if len(item[4]) == 1 else "")
            + (f" — ص {item[4][0]}–{item[4][-1]}" if len(item[4]) > 1 else "")
            for item in selected
        )
        return GeneratedAnswer(
            text,
            citations,
            "local-extractive-summary",
            True,
            status=AnswerStatus.ANSWER_FOUND,
            intent="document_summary",
        )
