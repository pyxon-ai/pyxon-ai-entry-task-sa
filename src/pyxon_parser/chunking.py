from __future__ import annotations

import os
import re
import uuid
from dataclasses import dataclass

from .analysis import ContentAnalyzer
from .arabic import normalize_for_search, strip_diacritics
from .models import Chunk, ChunkStrategy, DocumentAnalysis, ParsedDocument, TextBlock
from .structure import _CHAPTER_WORDS, FRONT_MATTER_KINDS, HEADING_KINDS, MARGINAL_KINDS

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?؟؛…])\s+")
# Kinds produced by the layout classifier; other kinds (docx/txt) fall back to
# the analyzer's heading heuristic.
_CLASSIFIED_KINDS = (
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


@dataclass(frozen=True)
class _Piece:
    """A character range [start, end) of one parsed block."""

    block: TextBlock
    start: int
    end: int

    @property
    def text(self) -> str:
        return self.block.text[self.start : self.end]

    def span(self) -> dict:
        base = self.block.metadata.get("source_spans") or ()
        if base and self.block.page is not None:
            origin = base[0]
            return {
                "page": self.block.page,
                "start": origin["start"] + self.start,
                "end": origin["start"] + self.end,
                "field": origin.get("field", "display_text"),
                "block_order": self.block.order,
            }
        return {
            "page": self.block.page,
            "block_order": self.block.order,
            "start": self.start,
            "end": self.end,
            "field": "block_text",
        }


@dataclass
class _Unit:
    pieces: list[_Piece]
    section: str | None
    role: str  # "body" or "front_matter"

    @property
    def text(self) -> str:
        return "\n\n".join(piece.text.strip() for piece in self.pieces)

    def __len__(self) -> int:
        return sum(len(piece.text) + 2 for piece in self.pieces)


def _join_sections(left: str | None, right: str | None) -> str | None:
    """Label of a chunk that spans short neighbouring sections (no duplicates)."""
    if not left or left == right:
        return right or left
    if not right or right in left.split(" · "):
        return left
    return f"{left} · {right}"


class IntelligentChunker:
    def __init__(
        self,
        target_chars: int = 1400,
        overlap_chars: int = 180,
        min_chars: int | None = None,
    ) -> None:
        resolved_min = min_chars if min_chars is not None else min(360, target_chars // 3)
        if (
            target_chars < 200
            or not 0 <= overlap_chars < target_chars
            or not 0 <= resolved_min < target_chars
        ):
            raise ValueError("Invalid chunk size or overlap")
        self.target_chars = target_chars
        self.overlap_chars = overlap_chars
        self.min_chars = resolved_min
        self.analyzer = ContentAnalyzer()

    @classmethod
    def from_environment(cls) -> IntelligentChunker:
        """Chunker sized from CHUNK_TARGET_CHARS / CHUNK_OVERLAP_CHARS / CHUNK_MIN_CHARS.

        Unset variables keep the defaults (1400 / 180 / 360); invalid combinations
        raise ``ValueError`` at start-up instead of producing silent bad chunks.
        """

        def read(name: str) -> int | None:
            value = os.getenv(name, "").strip()
            return int(value) if value else None

        target = read("CHUNK_TARGET_CHARS")
        overlap = read("CHUNK_OVERLAP_CHARS")
        return cls(
            target_chars=target if target is not None else 1400,
            overlap_chars=overlap if overlap is not None else 180,
            min_chars=read("CHUNK_MIN_CHARS"),
        )

    # ------------------------------------------------------------------ public
    def chunk(
        self, document_id: str, document: ParsedDocument, analysis: DocumentAnalysis
    ) -> list[Chunk]:
        dynamic = analysis.strategy == ChunkStrategy.DYNAMIC
        units = self._merge_short_units(self._units(document.blocks, dynamic))
        chunks: list[Chunk] = []
        for unit in units:
            text = unit.text.strip()
            if not text:
                continue
            position = len(chunks)
            pages = [p.block.page for p in unit.pieces if p.block.page is not None]
            chunks.append(
                Chunk(
                    id=str(
                        uuid.uuid5(uuid.NAMESPACE_URL, f"{document.sha256}:{position}:{text[:80]}")
                    ),
                    document_id=document_id,
                    position=position,
                    text=text,
                    normalized_text=normalize_for_search(text),
                    page_start=min(pages) if pages else None,
                    page_end=max(pages) if pages else None,
                    section=unit.section,
                    metadata={
                        "strategy": analysis.strategy.value,
                        "language": analysis.language,
                        "content_role": unit.role,
                        "source_pages": tuple(dict.fromkeys(pages)),
                        "source_spans": tuple(piece.span() for piece in unit.pieces),
                        "block_kinds": tuple(dict.fromkeys(p.block.kind for p in unit.pieces)),
                        "extraction_engines": tuple(
                            dict.fromkeys(
                                p.block.metadata.get("extraction_engine")
                                for p in unit.pieces
                                if p.block.metadata.get("extraction_engine")
                            )
                        ),
                    },
                )
            )
        return chunks

    # ----------------------------------------------------------------- helpers
    def _is_heading(self, block: TextBlock) -> bool:
        if block.kind in _CLASSIFIED_KINDS:
            return block.kind in HEADING_KINDS
        return self.analyzer._is_heading(block.text, block.kind)

    def _units(self, blocks: list[TextBlock], dynamic: bool) -> list[_Unit]:
        units: list[_Unit] = []
        current: _Unit | None = None
        chapter: str | None = None
        section: str | None = None

        def label() -> str | None:
            if chapter and section:
                return f"{chapter} › {section}"
            return section or chapter

        def close() -> None:
            nonlocal current
            if current and current.pieces:
                units.append(current)
            current = None

        for block in blocks:
            if block.kind in MARGINAL_KINDS or not block.text.strip():
                continue
            role = "front_matter" if block.kind in FRONT_MATTER_KINDS else "body"
            if self._is_heading(block):
                # A heading that itself names a chapter (e.g. per-chapter blocks of
                # an appendix) restarts the chapter level instead of nesting.
                if (
                    block.kind == "chapter_heading"
                    or block.kind not in _CLASSIFIED_KINDS
                    or _CHAPTER_WORDS.match(strip_diacritics(block.text.strip()))
                ):
                    chapter, section = block.text.strip(), None
                else:
                    section = block.text.strip()
                if dynamic:
                    close()
            if current is not None and current.role != role:
                close()
            if current is not None and dynamic and current.section != label() and role == "body":
                close()
            for piece in self._split_block(block):
                if current is not None and len(current) + len(piece.text) > self.target_chars:
                    tail = self._overlap(current) if role == "body" else []
                    close()
                    current = _Unit(tail, label() if role == "body" else None, role)
                if current is None:
                    current = _Unit([], label() if role == "body" else None, role)
                current.pieces.append(piece)
        close()
        return units

    def _split_block(self, block: TextBlock) -> list[_Piece]:
        """Split an over-long block at sentence (else word) boundaries."""
        text = block.text
        if len(text) <= self.target_chars:
            return [_Piece(block, 0, len(text))]
        pieces: list[_Piece] = []
        start = 0
        while start < len(text):
            end = self._nearest_boundary(text, start, min(start + self.target_chars, len(text)))
            trimmed = end
            while trimmed > start and text[trimmed - 1].isspace():
                trimmed -= 1
            pieces.append(_Piece(block, start, trimmed))
            start = end
            while start < len(text) and text[start].isspace():
                start += 1
        return pieces

    def _overlap(self, unit: _Unit) -> list[_Piece]:
        """Trailing sentences of a unit, reused at the start of the next one."""
        if not self.overlap_chars or not unit.pieces:
            return []
        last = unit.pieces[-1]
        text = last.text
        if len(text) <= self.overlap_chars:
            return []
        cut = len(text) - self.overlap_chars
        boundaries = [m.end() for m in _SENTENCE_BOUNDARY.finditer(text) if m.end() >= cut]
        if not boundaries:
            space = text.find(" ", cut)
            if space < 0:
                return []
            boundaries = [space + 1]
        offset = boundaries[0]
        if offset >= len(text):
            return []
        return [_Piece(last.block, last.start + offset, last.end)]

    def _merge_short_units(self, units: list[_Unit]) -> list[_Unit]:
        """Merge contextless fragments into a neighbour of the same role and section."""
        merged: list[_Unit] = []
        soft_max = int(self.target_chars * 1.2)
        pending = list(units)
        index = 0
        while index < len(pending):
            current = pending[index]
            if len(current.text) >= self.min_chars:
                merged.append(current)
                index += 1
                continue
            following = pending[index + 1] if index + 1 < len(pending) else None
            if (
                following is not None
                and following.role == current.role
                and len(current) + len(following) <= soft_max
                and (
                    current.role != "body"
                    or self._compatible(current, following)
                    or (
                        len(current) + len(following) <= self.target_chars
                        # a lone heading belongs to the text after it, not before
                        and not all(self._is_heading(p.block) for p in following.pieces)
                    )
                )
            ):
                section = (
                    following.section or current.section
                    if self._compatible(current, following)
                    else _join_sections(current.section, following.section)
                )
                pending[index + 1] = _Unit(current.pieces + following.pieces, section, current.role)
                index += 1
                continue
            previous = merged[-1] if merged else None
            if (
                previous is not None
                and previous.role == current.role
                and len(previous) + len(current) <= soft_max
                and (
                    current.role != "body"
                    or previous.section == current.section
                    or len(previous) + len(current) <= self.target_chars
                )
            ):
                previous.section = _join_sections(previous.section, current.section)
                previous.pieces.extend(current.pieces)
            else:
                merged.append(current)
            index += 1
        return merged

    def _compatible(self, left: _Unit, right: _Unit) -> bool:
        # A heading-only unit belongs with the text it introduces.
        if all(self._is_heading(piece.block) for piece in left.pieces):
            return True
        return left.section == right.section

    @staticmethod
    def _nearest_boundary(text: str, start: int, desired_end: int) -> int:
        if desired_end >= len(text):
            return len(text)
        window_start = max(start + 1, desired_end - 240)
        window = text[window_start : desired_end + 1]
        candidates = [match.end() + window_start for match in _SENTENCE_BOUNDARY.finditer(window)]
        if candidates:
            return candidates[-1]
        paragraph = text.rfind("\n", window_start, desired_end + 1)
        if paragraph > start:
            return paragraph
        space = text.rfind(" ", window_start, desired_end + 1)
        return space if space > start else desired_end
