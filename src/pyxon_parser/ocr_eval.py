"""Alignment-based evaluation of Arabic text extraction against verified transcriptions.

Every metric is computed on the same documented canonical form (see
:func:`pyxon_parser.arabic.canonicalize_arabic`) so that engines are compared on
content, not on Unicode encoding accidents such as presentation forms or line
breaks. Alignments use Levenshtein edit operations.

Definitions
-----------
* CER: character edit distance / reference length (with and without diacritics).
* WER: word edit distance / reference word count (with and without diacritics).
* Word-boundary precision/recall: base letters of both texts (no spaces, no
  diacritics) are aligned; a hypothesis boundary counts as correct when it maps
  to the same aligned position as a reference boundary.
* DER (diacritic error rate): base letters are aligned; over reference letters
  aligned to an identical hypothesis letter, the fraction whose set of attached
  marks differs. Letters without marks count (a missing or invented mark is an
  error). ``mark_recall`` and ``invented_marks_per_100_letters`` split the
  error into omissions and additions.
* Missing / hallucinated text: multiset word overlap without diacritics.
* Reading-order error: 1 - LCS(ref words, hyp words) / |multiset intersection|;
  0 when every shared word appears in the same relative order.
"""

from __future__ import annotations

import re
from collections import Counter

from rapidfuzz.distance import Levenshtein

from .arabic import ARABIC_MARKS, canonicalize_arabic, diacritic_diagnostics

_MARK = re.compile(f"[{ARABIC_MARKS}]")


def strip_marks(text: str) -> str:
    return _MARK.sub("", text)


def _letters_with_marks(text: str) -> tuple[str, list[str]]:
    """Return base letters (no spaces) and the sorted marks attached to each letter."""
    bases: list[str] = []
    marks: list[list[str]] = []
    for char in text:
        if _MARK.fullmatch(char):
            if marks:
                marks[-1].append(char)
        elif not char.isspace():
            bases.append(char)
            marks.append([])
    return "".join(bases), ["".join(sorted(group)) for group in marks]


def _aligned_pairs(reference: str, hypothesis: str) -> list[tuple[int, int]]:
    """Index pairs (ref, hyp) for characters aligned as equal by the edit script."""
    pairs: list[tuple[int, int]] = []
    for block in Levenshtein.opcodes(reference, hypothesis):
        if block.tag == "equal":
            pairs.extend(
                zip(
                    range(block.src_start, block.src_end),
                    range(block.dest_start, block.dest_end),
                    strict=True,
                )
            )
    return pairs


def _boundaries(text: str) -> tuple[str, set[int]]:
    compact: list[str] = []
    positions: set[int] = set()
    for char in strip_marks(text):
        if char.isspace():
            if compact:
                positions.add(len(compact))
        else:
            compact.append(char)
    positions.discard(len(compact))
    return "".join(compact), positions


def word_boundary_scores(reference: str, hypothesis: str) -> tuple[float, float]:
    ref_text, ref_bounds = _boundaries(reference)
    hyp_text, hyp_bounds = _boundaries(hypothesis)
    if not hyp_bounds:
        return (1.0 if not ref_bounds else 0.0), (1.0 if not ref_bounds else 0.0)
    # A boundary "before index i" maps through the letter at index i.
    mapping = {hyp: ref for ref, hyp in _aligned_pairs(ref_text, hyp_text)}
    mapped = {mapping[position] for position in hyp_bounds if position in mapping}
    correct = len(mapped & ref_bounds)
    precision = correct / len(hyp_bounds)
    recall = correct / len(ref_bounds) if ref_bounds else 1.0
    return precision, recall


def diacritic_scores(reference: str, hypothesis: str) -> dict[str, float]:
    ref_bases, ref_marks = _letters_with_marks(reference)
    hyp_bases, hyp_marks = _letters_with_marks(hypothesis)
    pairs = _aligned_pairs(ref_bases, hyp_bases)
    if not pairs:
        return {"der": 1.0, "mark_recall": 0.0, "invented_marks_per_100_letters": 0.0}
    wrong = sum(ref_marks[r] != hyp_marks[h] for r, h in pairs)
    ref_total = sum(len(ref_marks[r]) for r, _ in pairs)
    hyp_total = sum(len(hyp_marks[h]) for _, h in pairs)
    recovered = sum(sum((Counter(ref_marks[r]) & Counter(hyp_marks[h])).values()) for r, h in pairs)
    invented = sum(sum((Counter(hyp_marks[h]) - Counter(ref_marks[r])).values()) for r, h in pairs)
    precision = recovered / hyp_total if hyp_total else 1.0
    recall = recovered / ref_total if ref_total else 1.0
    return {
        "der": wrong / len(pairs),
        "mark_recall": recall,
        "mark_precision": precision,
        "mark_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "invented_marks_per_100_letters": 100.0 * invented / len(pairs),
        "misattached_marks": float(_misattached_marks(pairs, ref_marks, hyp_marks)),
    }


def _misattached_marks(
    pairs: list[tuple[int, int]], ref_marks: list[str], hyp_marks: list[str]
) -> int:
    """Marks present on a hypothesis letter but missing there, while the same mark is
    missing from the neighbouring reference letter: a mark attached one letter off."""
    count = 0
    for index, (r, h) in enumerate(pairs):
        extra = Counter(hyp_marks[h]) - Counter(ref_marks[r])
        if not extra:
            continue
        for neighbour in (index - 1, index + 1):
            if not 0 <= neighbour < len(pairs):
                continue
            nr, nh = pairs[neighbour]
            missing = Counter(ref_marks[nr]) - Counter(hyp_marks[nh])
            shifted = extra & missing
            count += sum(shifted.values())
            extra -= shifted
    return count


def _lcs_length(left: list[str], right: list[str]) -> int:
    # Indel distance = len(a) + len(b) - 2 * LCS.
    distance = Levenshtein.distance(left, right, weights=(1, 1, 2))
    return (len(left) + len(right) - distance) // 2


def evaluate_transcription(reference: str, hypothesis: str) -> dict[str, float]:
    ref = canonicalize_arabic(reference)
    hyp = canonicalize_arabic(hypothesis)
    ref_plain, hyp_plain = strip_marks(ref), strip_marks(hyp)
    ref_words, hyp_words = ref_plain.split(), hyp_plain.split()
    shared = sum((Counter(ref_words) & Counter(hyp_words)).values())
    precision, recall = word_boundary_scores(ref, hyp)
    diacritics = diacritic_scores(ref, hyp)
    mark_diagnostics = diacritic_diagnostics(hypothesis)
    return {
        "cer_with_diacritics": Levenshtein.distance(ref, hyp) / max(len(ref), 1),
        "cer_without_diacritics": Levenshtein.distance(ref_plain, hyp_plain)
        / max(len(ref_plain), 1),
        "wer_with_diacritics": Levenshtein.distance(ref.split(), hyp.split())
        / max(len(ref.split()), 1),
        "wer_without_diacritics": Levenshtein.distance(ref_words, hyp_words)
        / max(len(ref_words), 1),
        "word_boundary_precision": precision,
        "word_boundary_recall": recall,
        **diacritics,
        "detached_marks": float(mark_diagnostics["detached_marks"]),
        "duplicate_marks": float(mark_diagnostics["duplicate_marks"]),
        "combining_order_violations": float(mark_diagnostics["combining_order_violations"]),
        "missing_text_rate": 1.0 - shared / max(len(ref_words), 1),
        "hallucinated_text_rate": 1.0 - shared / max(len(hyp_words), 1) if hyp_words else 0.0,
        "reading_order_error": 1.0 - _lcs_length(ref_words, hyp_words) / shared if shared else 1.0,
        "reference_chars": float(len(ref)),
        "hypothesis_chars": float(len(hyp)),
    }
