"""Document structure classification for PDF layout blocks.

Kinds are decided from typography (font size relative to the body text,
weight, centering), page position (margins, front-matter zone), repetition
across pages, numbering patterns and a small set of semantic cues. No single
regex decides a heading on its own.

Kinds
-----
cover, book_title, title_page, publisher_metadata, copyright,
table_of_contents, chapter_heading, section_heading, body_paragraph,
dialogue, caption, header, footer, page_number.

Only chapter_heading and section_heading may open a section. Front matter
(cover .. table_of_contents) is preserved, searchable, and kept out of the
content summary and section tracking.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from .arabic import normalize_for_search
from .pdf_layout import LayoutBlock

FRONT_MATTER_KINDS = frozenset(
    {"cover", "book_title", "title_page", "publisher_metadata", "copyright", "table_of_contents"}
)
MARGINAL_KINDS = frozenset({"header", "footer", "page_number"})
HEADING_KINDS = frozenset({"chapter_heading", "section_heading"})
NON_CONTENT_KINDS = FRONT_MATTER_KINDS | MARGINAL_KINDS

_DIGITS = "0-9٠-٩۰-۹"
_PAGE_NUMBER = re.compile(rf"^[\s\-–—]*[{_DIGITS}]{{1,4}}[\s\-–—]*$")
_NUMBERED = re.compile(rf"^\s*[(\[]?\s*[{_DIGITS}]{{1,3}}\s*[)\].:\-–]")
_TOC_ENTRY = re.compile(rf"[{_DIGITS}]{{1,4}}\s*$")
_CHAPTER_WORDS = re.compile(
    r"^(?:الفصل|الباب|الجزء|المقدمة|مقدمة|تمهيد|الخاتمة|خاتمة|chapter|part)\b", re.I
)
_TOC_WORDS = re.compile(r"^(?:المحتويات|الفهرس|فهرس|contents|table of contents)$", re.I)
_COPYRIGHT = re.compile(r"(?:©|حقوق|محفوظة|copyright|all rights reserved|يمنع|بأي شكل)", re.I)
_PUBLISHER = re.compile(
    r"(?:https?://|www\.|@|isbn|ردمك|الناشر|للنشر|مؤسسة|الطبعة|الإيداع|الايداع|رقم|هاتف|"
    r"البريد|تصميم|الغلاف|المملكة|شارع|ص\.ب|publisher|edition|\b[A-Z]{1,2}\d)",
    re.I,
)


@dataclass
class ClassifiedBlock:
    page: int
    block: LayoutBlock
    kind: str
    reasons: tuple[str, ...]


def _key(text: str) -> str:
    return re.sub(rf"[{_DIGITS}]+", "#", normalize_for_search(text))


def classify_document(
    pages: list[list[LayoutBlock]],
    page_heights: list[float],
    image_boxes: list[list[tuple[float, float, float, float]]] | None = None,
    page_widths: list[float] | None = None,
) -> list[list[ClassifiedBlock]]:
    chars = Counter()
    for blocks in pages:
        for block in blocks:
            chars[round(block.size, 1)] += len(block.text)
    body = chars.most_common(1)[0][0] if chars else 12.0

    # Slide decks: landscape pages. They repeat titles, citations and code across
    # consecutive build slides, so a running header/footer there must recur on a
    # substantial share of slides, not just on two pages.
    landscape = (
        bool(page_widths)
        and sum(width > height for width, height in zip(page_widths, page_heights, strict=True))
        > len(pages) / 2
    )
    min_repeats = max(3, round(0.3 * len(pages))) if landscape else 2

    margins: Counter[str] = Counter()
    for blocks, height in zip(pages, page_heights, strict=True):
        seen = {
            _key(b.text)
            for b in blocks
            if (b.bbox[3] <= 0.12 * height or b.bbox[1] >= 0.9 * height) and len(b.text) <= 120
        }
        margins.update(seen)
    repeated = {key for key, count in margins.items() if count >= min_repeats}

    # Front matter ends at the first page that opens a chapter or carries body prose.
    # Prose is either two long body-size blocks (book layout) or several body-size
    # blocks totalling >= 500 characters (Word/report layouts split paragraphs into
    # shorter blocks). Copyright/publisher lines never count as prose.
    # Front matter is also capped: at most half of the document and 8 pages, so
    # short documents, reports and slide decks are not swallowed by it.
    # Slide decks (landscape pages) have at most a title slide as front matter.
    front_matter_cap = 1 if landscape and len(pages) > 1 else min(8, len(pages) // 2)
    first_content_page = front_matter_cap + 1
    for index, blocks in enumerate(pages[:front_matter_cap], start=1):
        body_blocks = [
            b
            for b in blocks
            if abs(b.size - body) <= 0.6
            and not _COPYRIGHT.search(b.text)
            and not _PUBLISHER.search(b.text)
        ]
        prose = [b for b in body_blocks if len(b.text) >= 220]
        large = [b for b in blocks if b.size >= 1.3 * body and _CHAPTER_WORDS.match(b.text)]
        body_chars = sum(len(b.text) for b in body_blocks)
        if large or len(prose) >= 2 or (len(body_blocks) >= 3 and body_chars >= 500):
            first_content_page = index
            break

    result: list[list[ClassifiedBlock]] = []
    for index, (blocks, height) in enumerate(zip(pages, page_heights, strict=True), start=1):
        images = (image_boxes[index - 1] if image_boxes else []) or []
        toc_page = any(_TOC_WORDS.match(b.text.strip()) for b in blocks) or (
            index < first_content_page
            and sum(bool(_TOC_ENTRY.search(line.text)) for b in blocks for line in b.lines) >= 4
        )
        page_result: list[ClassifiedBlock] = []
        for block in blocks:
            kind, reasons = _classify(
                block,
                index,
                height,
                body,
                repeated,
                first_content_page,
                toc_page,
                images,
                page_result[-1].kind if page_result else None,
                slides=landscape,
            )
            page_result.append(ClassifiedBlock(index, block, kind, reasons))
        result.append(page_result)
    return result


def _classify(
    block: LayoutBlock,
    page: int,
    height: float,
    body: float,
    repeated: set[str],
    first_content_page: int,
    toc_page: bool,
    images: list[tuple[float, float, float, float]],
    previous_kind: str | None,
    *,
    slides: bool = False,
) -> tuple[str, tuple[str, ...]]:
    text = block.text.strip()
    top, bottom = block.bbox[1], block.bbox[3]
    in_top, in_bottom = bottom <= 0.12 * height, top >= 0.9 * height
    relative = block.size / body if body else 1.0
    single_line = len(block.lines) == 1
    if (in_top or in_bottom) and _PAGE_NUMBER.match(text):
        return "page_number", ("digits only", "page margin")
    # Running headers/footers are set at or below body size; a large repeated line in
    # the top margin is a title (e.g. a slide title repeated across build slides).
    if (in_top or in_bottom) and _key(text) in repeated and (in_bottom or relative < 1.15):
        return ("header" if in_top else "footer"), ("repeats in margin on >=2 pages",)
    # On slides a small line at the bottom is usually a citation, i.e. content.
    if (
        not slides
        and page >= first_content_page
        and (in_top or in_bottom)
        and single_line
        and relative < 0.95
    ):
        return ("header" if in_top else "footer"), ("small single line in page margin",)
    if page < first_content_page:
        if toc_page:
            return "table_of_contents", ("front matter", "contents page")
        if _COPYRIGHT.search(text):
            return "copyright", ("front matter", "rights statement")
        if relative < 0.95 or _PUBLISHER.search(text):
            return "publisher_metadata", (
                "front matter",
                f"font {relative:.2f}x body" if relative < 0.95 else "publisher/contact cue",
            )
        if page == 1:
            return "cover", ("first page",)
        if relative >= 1.3:
            return "book_title", ("front matter", f"font {relative:.2f}x body")
        return "title_page", ("front matter",)
    if images and relative < 0.95 and single_line and len(text) <= 160:
        for _x0, y0, _x1, y1 in images:
            if (
                -0.06 * height <= top - y1 <= 0.06 * height
                or -0.06 * height <= y0 - bottom <= 0.06 * height
            ):
                return "caption", ("small text adjacent to image",)
    if relative >= 1.3 and single_line and len(text) <= 80:
        if previous_kind == "chapter_heading":
            return "chapter_subtitle", ("large line directly under a chapter heading",)
        return "chapter_heading", (f"font {relative:.2f}x body",)
    if (
        single_line
        and len(text) <= 80
        and block.bold_ratio >= 0.8
        and not text.endswith((".", "؟", "!", "،", ":"))
    ):
        reasons = ["bold single line"]
        if _NUMBERED.match(text):
            reasons.append("numbered")
        if relative >= 1.08:
            reasons.append(f"font {relative:.2f}x body")
        return "section_heading", tuple(reasons)
    if block.starts_with_bold and ":" in text[: block.bold_prefix + 90] and block.bold_prefix <= 40:
        return "dialogue", ("bold speaker label",)
    return "body_paragraph", ()
