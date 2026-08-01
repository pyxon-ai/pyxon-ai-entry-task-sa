"""
chunker.py
Fixed and dynamic chunking strategies, plus the heuristic that decides
which one to use for a given document.

Decision heuristic (documented for the PR write-up):
  We look at two structural signals from the parsed document:
    1. heading_ratio   - fraction of paragraphs that look like headings
                          (sections/chapters/titles detected during parsing)
    2. length_variance  - coefficient of variation of paragraph lengths
  A document with real structure (headings present) AND uneven paragraph
  sizes (e.g. a book: short heading lines mixed with long body text) is
  the case dynamic/structure-aware chunking was built for. A document
  that is short and/or highly uniform in paragraph length (a form, a
  one-page report, a cover letter) gains nothing from structural
  splitting, so we use fixed-size chunking instead -- it's cheaper and
  produces more uniformly-sized, embedding-friendly chunks.

Both strategies are sentence-boundary aware so we never cut a sentence
(English or Arabic) in half, and both preserve Arabic diacritics since
nothing here transforms the underlying text -- we only ever slice it.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass
from pathlib import Path

from .parser import ParsedDocument

# Sentence boundaries for both English and Arabic punctuation.
# Arabic uses '،' (comma, U+060C) and '؟' (question mark, U+061F) in
# addition to the standard '.', '!', '?'.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?؟])\s+")


@dataclass
class Chunk:
    text: str
    chunk_id: str
    strategy: str          # "fixed" | "dynamic"
    source_path: str
    order: int
    section_title: str | None = None


def _split_sentences(text: str) -> list[str]:
    sentences = _SENTENCE_SPLIT_RE.split(text)
    return [s.strip() for s in sentences if s.strip()]


def decide_strategy(doc: ParsedDocument) -> str:
    """Return 'fixed' or 'dynamic' based on structure signals."""
    n_paragraphs = len(doc.paragraphs)
    if n_paragraphs < 3:
        return "fixed"  # too short to benefit from structural splitting

    heading_ratio = len(doc.heading_indices) / n_paragraphs
    lengths = [len(p) for p in doc.paragraphs]
    mean_len = statistics.mean(lengths)
    stdev_len = statistics.pstdev(lengths) if len(lengths) > 1 else 0
    coeff_variation = (stdev_len / mean_len) if mean_len else 0

    has_real_structure = heading_ratio >= 0.03  # at least ~1 heading per 30 paragraphs
    is_uneven = coeff_variation >= 0.6
    # Nearly every paragraph is itself a distinct headed entry -- true for
    # a resume/CV where each role or project is its own dated paragraph.
    # These tend to be *similar* in length (one entry per paragraph), so
    # the variance check above won't fire, but the structure is just as
    # real as a book's chapters -- it's uniform structure, not an absence
    # of it, so it earns dynamic chunking on the heading ratio alone.
    is_mostly_headings = heading_ratio >= 0.5

    if has_real_structure and (is_uneven or is_mostly_headings):
        return "dynamic"
    return "fixed"


def chunk_fixed(doc: ParsedDocument, chunk_size: int = 800, overlap: int = 120) -> list[Chunk]:
    """Sliding-window chunking over the full text, breaking on sentence
    boundaries near the target size rather than mid-sentence."""
    sentences = _split_sentences(doc.text)
    chunks: list[Chunk] = []
    current: list[str] = []
    current_len = 0
    order = 0

    def flush(overlap_sentences: list[str]):
        nonlocal current, current_len, order
        if not current:
            return
        text = " ".join(current)
        chunks.append(Chunk(
            text=text, chunk_id=f"{Path(doc.source_path).stem}-fixed-{order}",
            strategy="fixed", source_path=doc.source_path, order=order,
        ))
        order += 1
        current = list(overlap_sentences)
        current_len = sum(len(s) for s in current)

    for sent in sentences:
        if current_len + len(sent) > chunk_size and current:
            # keep the tail sentences as overlap context for the next chunk
            overlap_sents, acc = [], 0
            for s in reversed(current):
                if acc >= overlap:
                    break
                overlap_sents.insert(0, s)
                acc += len(s)
            flush(overlap_sents)
        current.append(sent)
        current_len += len(sent)

    flush([])
    return [c for c in chunks if c.text.strip()]


def chunk_dynamic(doc: ParsedDocument, max_section_size: int = 1000, overlap: int = 120) -> list[Chunk]:
    """Split on detected headings first (structure-aware), then apply
    fixed-style splitting *within* any section still too long."""
    chunks: list[Chunk] = []
    order = 0
    heading_set = set(doc.heading_indices)

    sections: list[tuple[str | None, list[str]]] = []
    current_title: str | None = None
    current_body: list[str] = []
    # A short heading line (a real "# Chapter 3") is a title waiting for
    # separate body paragraphs to follow. A long "heading" paragraph is
    # already a complete, self-contained entry -- title and body merged
    # into one block, as with a resume entry -- so it needs to be closed
    # out immediately as its own section rather than left waiting for a
    # body that will never arrive separately.
    SHORT_HEADING_LIMIT = 150

    for i, para in enumerate(doc.paragraphs):
        if i in heading_set:
            if current_body or current_title:
                sections.append((current_title, current_body))
                current_title, current_body = None, []
            if len(para) <= SHORT_HEADING_LIMIT:
                current_title = para
            else:
                sections.append((None, [para]))
        else:
            current_body.append(para)
    if current_body or current_title:
        sections.append((current_title, current_body))

    for title, body_paras in sections:
        body_text = " ".join(body_paras).strip()
        if not body_text:
            continue
        if len(body_text) <= max_section_size:
            chunks.append(Chunk(
                text=(f"{title}\n{body_text}" if title else body_text),
                chunk_id=f"{Path(doc.source_path).stem}-dyn-{order}",
                strategy="dynamic", source_path=doc.source_path,
                order=order, section_title=title,
            ))
            order += 1
        else:
            # section too long -> sub-chunk it, but keep section_title as context
            sentences = _split_sentences(body_text)
            current, current_len = [], 0
            for sent in sentences:
                if current_len + len(sent) > max_section_size and current:
                    text = " ".join(current)
                    chunks.append(Chunk(
                        text=(f"{title}\n{text}" if title else text),
                        chunk_id=f"{Path(doc.source_path).stem}-dyn-{order}",
                        strategy="dynamic", source_path=doc.source_path,
                        order=order, section_title=title,
                    ))
                    order += 1
                    tail = current[-1] if current else ""
                    current = [tail] if len(tail) < overlap else []
                    current_len = len(tail) if current else 0
                current.append(sent)
                current_len += len(sent)
            if current:
                text = " ".join(current)
                chunks.append(Chunk(
                    text=(f"{title}\n{text}" if title else text),
                    chunk_id=f"{Path(doc.source_path).stem}-dyn-{order}",
                    strategy="dynamic", source_path=doc.source_path,
                    order=order, section_title=title,
                ))
                order += 1

    return chunks


def chunk_document(doc: ParsedDocument, strategy: str | None = None) -> list[Chunk]:
    """Main entry point. If strategy is None, decide_strategy() picks it."""
    chosen = strategy or decide_strategy(doc)
    if chosen == "dynamic":
        return chunk_dynamic(doc)
    return chunk_fixed(doc)

