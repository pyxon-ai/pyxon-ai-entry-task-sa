"""Chunking quality benchmark: coverage, provenance and size statistics per strategy.

Usage:
    python scripts/chunking_quality.py <out.json> <file> [<file> ...]

For every document it runs the production chunker three ways (auto = the analyzer's
choice, forced fixed, forced dynamic) and an ablation that disables the cross-section
merge of short units (the remediation-round-2 change), then measures:

* coverage   - share of non-whitespace block characters that reach at least one chunk
* lost_chars - non-whitespace block characters that reach no chunk (marginal kinds such
               as running headers are excluded by design and reported separately)
* overlap    - characters that appear in more than one chunk / total chunk characters
* provenance - every chunk's ``source_spans`` count equals its pieces and each span's
               page is one of the chunk's ``source_pages``
* boundaries - chunks that start or end inside a word, chunks that mix sections
* sizes      - count, min / median / mean / max characters, chunks under ``min_chars``

Only statistics are written; no document text leaves the machine.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

from pyxon_parser.analysis import ContentAnalyzer
from pyxon_parser.chunking import IntelligentChunker, _Unit
from pyxon_parser.models import ChunkStrategy
from pyxon_parser.parsers import DocumentParser
from pyxon_parser.structure import MARGINAL_KINDS


class SameSectionOnlyChunker(IntelligentChunker):
    """Ablation: short units merge only within their own section (pre-round-2 rule)."""

    def _merge_short_units(self, units: list[_Unit]) -> list[_Unit]:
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
                and (current.role != "body" or self._compatible(current, following))
            ):
                section = following.section or current.section
                pending[index + 1] = _Unit(current.pieces + following.pieces, section, current.role)
                index += 1
                continue
            previous = merged[-1] if merged else None
            if (
                previous is not None
                and previous.role == current.role
                and len(previous) + len(current) <= soft_max
                and (current.role != "body" or previous.section == current.section)
            ):
                previous.pieces.extend(current.pieces)
            else:
                merged.append(current)
            index += 1
        return merged


def _word_char(char: str) -> bool:
    return char.isalnum() or "ً" <= char <= "ْ" or char == "ٰ"


def measure(chunker: IntelligentChunker, document, analysis) -> dict:
    started = time.perf_counter()
    chunks = chunker.chunk("doc", document, analysis)
    elapsed = (time.perf_counter() - started) * 1000
    dynamic = analysis.strategy == ChunkStrategy.DYNAMIC
    units = [
        unit
        for unit in chunker._merge_short_units(chunker._units(document.blocks, dynamic))
        if unit.text.strip()
    ]
    covered: dict[int, set[int]] = {}
    hits = 0
    mid_word = 0
    for unit in units:
        for piece in unit.pieces:
            positions = covered.setdefault(id(piece.block), set())
            for offset in range(piece.start, piece.end):
                if not piece.block.text[offset].isspace():
                    if offset in positions:
                        hits += 1
                    positions.add(offset)
        first, last = unit.pieces[0], unit.pieces[-1]
        if (
            first.start > 0
            and _word_char(first.block.text[first.start - 1])
            and _word_char(first.block.text[first.start])
        ):
            mid_word += 1
        if (
            last.end < len(last.block.text)
            and _word_char(last.block.text[last.end - 1])
            and (_word_char(last.block.text[last.end]))
        ):
            mid_word += 1
    total = lost = marginal = 0
    for block in document.blocks:
        visible = sum(1 for char in block.text if not char.isspace())
        if block.kind in MARGINAL_KINDS:
            marginal += visible
            continue
        total += visible
        lost += visible - len(covered.get(id(block), ()))
    provenance_errors = 0
    for chunk in chunks:
        pages = set(chunk.metadata["source_pages"])
        for span in chunk.metadata["source_spans"]:
            if span["page"] is not None and span["page"] not in pages:
                provenance_errors += 1
    if len(chunks) != len(units):
        provenance_errors += abs(len(chunks) - len(units))
    else:
        provenance_errors += sum(
            len(chunk.metadata["source_spans"]) != len(unit.pieces)
            for chunk, unit in zip(chunks, units, strict=True)
        )
    sizes = [len(chunk.text) for chunk in chunks] or [0]
    chunk_chars = sum(sizes)
    return {
        "strategy": analysis.strategy.value,
        "chunks": len(chunks),
        "chars_min": min(sizes),
        "chars_median": statistics.median(sizes),
        "chars_mean": round(statistics.fmean(sizes), 1),
        "chars_max": max(sizes),
        "under_min_chars": sum(size < chunker.min_chars for size in sizes),
        "coverage": round(1 - lost / total, 6) if total else 1.0,
        "lost_chars": lost,
        "marginal_chars_excluded": marginal,
        "overlap_ratio": round(hits / chunk_chars, 4) if chunk_chars else 0.0,
        "multi_section_chunks": sum(" · " in (chunk.section or "") for chunk in chunks),
        "mid_word_boundaries": mid_word,
        "provenance_errors": provenance_errors,
        "ids_unique": len({chunk.id for chunk in chunks}) == len(chunks),
        "chunking_ms": round(elapsed, 1),
    }


def main() -> None:
    out = Path(sys.argv[1])
    parser, analyzer = DocumentParser(), ContentAnalyzer()
    production = IntelligentChunker.from_environment()
    ablation = SameSectionOnlyChunker(
        production.target_chars, production.overlap_chars, production.min_chars
    )
    results = []
    for path in map(Path, sys.argv[2:]):
        document = parser.parse(path.name, path.read_bytes())
        analysis = analyzer.analyze(document)
        record = {
            "file": path.name,
            "format": path.suffix.lstrip("."),
            "language": analysis.language,
            "headings": analysis.heading_count,
            "paragraphs": analysis.paragraph_count,
            "length_variation": round(analysis.length_variation, 3),
            "pages": document.metadata.get("total_pdf_pages"),
            "words": len(document.text.split()),
            "auto_strategy": analysis.strategy.value,
            "auto_reasons": list(analysis.reasons),
            "auto": measure(production, document, analysis),
            "fixed": measure(production, document, replace(analysis, strategy=ChunkStrategy.FIXED)),
            "dynamic": measure(
                production, document, replace(analysis, strategy=ChunkStrategy.DYNAMIC)
            ),
            "auto_same_section_only": measure(ablation, document, analysis),
        }
        results.append(record)
        print(
            f"{path.name}: auto={record['auto_strategy']} chunks={record['auto']['chunks']} "
            f"coverage={record['auto']['coverage']} "
            f"ablation={record['auto_same_section_only']['chunks']}"
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "chunker": {
                    "target_chars": production.target_chars,
                    "overlap_chars": production.overlap_chars,
                    "min_chars": production.min_chars,
                },
                "documents": results,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
