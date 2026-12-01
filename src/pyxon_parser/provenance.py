"""Provenance validation for chunks.

Checks, for every chunk:

1. span integrity: each ``source_span`` resolves, in the stored page
   ``display_text``, to text that appears verbatim in the chunk;
2. page bounds: ``page_start``/``page_end`` equal the min/max span page and
   ``source_pages`` lists exactly the span pages;
3. coverage: every page holding content blocks is covered by some chunk;
4. geometry (PDF, native-layout blocks): the letters of each block match the
   letters the PDF paints inside the block's bounding box on that physical
   page. Letters are compared as multisets, so the check is independent of
   the (possibly corrupt) order in which the text layer stores them. This
   ties a chunk to a region of the page image; it is not an OCR check.
"""

from __future__ import annotations

import re
from collections import Counter

from .arabic import canonicalize_arabic

_LETTER = re.compile(r"[ء-يٱ-ۓA-Za-z0-9٠-٩]")
_FOLD = str.maketrans("أإآٱىة", "اااايه")


def _letters(text: str) -> Counter[str]:
    return Counter(_LETTER.findall(canonicalize_arabic(text).translate(_FOLD)))


def letter_overlap(left: str, right: str) -> float:
    """F1 of the two letter multisets (1.0 = same letters)."""
    a, b = _letters(left), _letters(right)
    if not a and not b:
        return 1.0
    common = sum((a & b).values())
    if not common:
        return 0.0
    precision, recall = common / sum(b.values()), common / sum(a.values())
    return 2 * precision * recall / (precision + recall)


def validate_provenance(
    chunks,
    page_texts: dict[int, str],
    content_pages: set[int],
    *,
    pdf_content: bytes | None = None,
    page_blocks: dict[int, list[dict]] | None = None,
    geometry_threshold: float = 0.9,
) -> dict:
    span_errors: list[dict] = []
    bound_errors: list[dict] = []
    covered: set[int] = set()
    total_spans = 0
    for chunk in chunks:
        spans = chunk.metadata.get("source_spans", ())
        pages = [span["page"] for span in spans if span.get("page") is not None]
        covered.update(pages)
        for span in spans:
            if span.get("field") != "display_text":
                continue
            total_spans += 1
            stored = page_texts.get(span["page"], "")
            excerpt = stored[span["start"] : span["end"]].strip()
            if not excerpt or excerpt not in chunk.text:
                span_errors.append(
                    {
                        "chunk": chunk.position,
                        "page": span["page"],
                        "span": (span["start"], span["end"]),
                    }
                )
        if pages and (
            chunk.page_start != min(pages)
            or chunk.page_end != max(pages)
            or tuple(chunk.metadata.get("source_pages", ())) != tuple(dict.fromkeys(pages))
        ):
            bound_errors.append({"chunk": chunk.position, "pages": tuple(dict.fromkeys(pages))})

    geometry = {"checked_blocks": 0, "failed_blocks": []}
    if pdf_content and page_blocks:
        import fitz

        with fitz.open(stream=pdf_content, filetype="pdf") as document:
            for page_number, blocks in page_blocks.items():
                page = document[page_number - 1]
                for block in blocks:
                    bbox = block.get("bbox")
                    if not bbox or block.get("engine") not in {None, "native-glyph-layout"}:
                        continue
                    painted = page.get_text("text", clip=fitz.Rect(bbox) + (-1, -1, 1, 1))
                    score = letter_overlap(block["text"], painted)
                    geometry["checked_blocks"] += 1
                    if score < geometry_threshold:
                        geometry["failed_blocks"].append(
                            {
                                "page": page_number,
                                "kind": block.get("kind"),
                                "score": round(score, 3),
                            }
                        )
    missing = sorted(content_pages - covered)
    return {
        "chunks": len(chunks),
        "spans_checked": total_spans,
        "span_errors": span_errors,
        "page_bound_errors": bound_errors,
        "content_pages": len(content_pages),
        "uncovered_content_pages": missing,
        "geometry_checked_blocks": geometry["checked_blocks"],
        "geometry_failed_blocks": geometry["failed_blocks"],
        "valid": not span_errors
        and not bound_errors
        and not missing
        and not geometry["failed_blocks"],
    }
