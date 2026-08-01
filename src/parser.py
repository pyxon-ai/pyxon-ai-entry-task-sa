"""
parser.py
Loads PDF / DOCX / TXT files and returns clean, structure-aware text.

Design note on Arabic support:
We never run any ASCII-only filtering, transliteration, or unicode
normalization that would strip combining marks. Arabic diacritics
(tashkeel: fatha U+064B, damma U+064C, kasra U+064D, sukun U+0652,
shadda U+0651, etc.) are Unicode combining characters that ride on
top of the base letters. As long as we read files as UTF-8 and avoid
NFKD-style normalization or regexes that whitelist a narrow character
range, they survive untouched all the way through the pipeline.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader
from docx import Document as DocxDocument

# Arabic justification character (kashida/tatweel, U+0640). PDF text
# extraction routinely pulls this in as a literal character since it's
# used to visually stretch words to fill a line -- purely cosmetic, no
# semantic content, but it silently breaks character-level matching
# between a cleanly-typed query and text that happens to be justified.
_TATWEEL_RE = re.compile("\u0640+")


def _strip_justification_chars(text: str) -> str:
    return _TATWEEL_RE.sub("", text)


@dataclass
class ParsedDocument:
    """Container for a parsed document plus lightweight structure signals
    the chunker will use to decide fixed vs. dynamic chunking."""

    text: str
    source_path: str
    file_type: str
    # One entry per paragraph/block, in order.
    paragraphs: list[str] = field(default_factory=list)
    # Paragraph indices that look like headings (structural markers).
    heading_indices: list[int] = field(default_factory=list)


HEADING_PATTERNS = [
    r"^\s*#{1,6}\s+.+",                      # markdown-style headings
    r"^\s*(chapter|section|part)\s+\w+",     # "Chapter 3", "Section 2"
    r"^\s*\d+(\.\d+)*\s+[A-Za-z\u0600-\u06FF].{0,80}$",  # "1.2 Title" (incl. Arabic block)
    r"^\s*[الفصل|الباب|الجزء]{1,}\s+.+",      # Arabic "Chapter/Part/Section"
    r"^[A-Z0-9 \-:]{4,80}$",                 # ALL CAPS short line
]
_HEADING_RE = re.compile("|".join(HEADING_PATTERNS), re.IGNORECASE)

_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?"
# A month-year date range ("Aug 2023 - Nov 2023", "Jan 2024 - Present") is a
# strong, general signal that a new entry is starting -- true for resumes,
# but just as much for changelogs, timelines, and project histories. This
# matters because PDF text extraction routinely drops the blank-line
# spacing that would otherwise separate one entry from the next (a resume
# can extract as a single giant "paragraph" with no blank lines at all),
# leaving the parser with no structural signal unless it looks for one
# beyond whitespace.
_DATE_RANGE_RE = re.compile(
    rf"{_MONTH}\s+\d{{4}}\s*[-–—to]+\s*(?:{_MONTH}\s+\d{{4}}|present|current)",
    re.IGNORECASE,
)


def _looks_like_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    # Short whole-line patterns: markdown headers, "Chapter 3", ALL CAPS.
    if len(stripped) <= 120 and _HEADING_RE.match(stripped):
        return True
    # A date range near the *start* of a paragraph marks it as a dated
    # entry's own header -- true whether that paragraph is one short
    # line or a full multi-sentence block (as with a resume entry whose
    # title, body, and bullets all merged into one block during PDF
    # extraction). Don't apply the short-line length cutoff here.
    return bool(_DATE_RANGE_RE.search(stripped[:200]))


# A sentence ending right before a capitalized word, or a bullet marker,
# is where a new resume/CV entry's title plausibly starts.
_ENTRY_BOUNDARY_HINT_RE = re.compile(r"[.!?]\s+(?=[A-Z\u0600-\u06FF])|[●•]\s*")


def _split_paragraphs(raw_text: str) -> list[str]:
    """Split on blank lines, then further split blocks that contain
    multiple date ranges glued together with no blank-line separation
    at all -- the common case for a resume/CV whose PDF text extraction
    dropped the spacing that would normally mark one entry from the next.
    """
    text = raw_text.replace("\r\n", "\n")
    blocks = re.split(r"\n\s*\n", text)

    paragraphs: list[str] = []
    for block in blocks:
        block = block.strip()
        if not block:
            continue

        date_matches = list(_DATE_RANGE_RE.finditer(block))
        if len(date_matches) <= 1:
            paragraphs.append(block)
            continue

        # For every date range after the first, the new entry's title
        # doesn't start at the date range itself -- it starts earlier,
        # right after the previous entry's last sentence or bullet. Find
        # that boundary and split there instead of at the date match.
        split_points: list[int] = []
        for m in date_matches[1:]:
            best = None
            for hint in _ENTRY_BOUNDARY_HINT_RE.finditer(block, 0, m.start()):
                best = hint.end()
            if best is not None and (not split_points or best > split_points[-1]):
                split_points.append(best)

        start = 0
        for point in split_points:
            paragraphs.append(block[start:point].strip())
            start = point
        paragraphs.append(block[start:].strip())

    return [p for p in paragraphs if p]


def parse_txt(path: str | Path) -> ParsedDocument:
    raw = _strip_justification_chars(Path(path).read_text(encoding="utf-8"))
    paragraphs = _split_paragraphs(raw)
    headings = [i for i, p in enumerate(paragraphs) if _looks_like_heading(p)]
    return ParsedDocument(
        text=raw, source_path=str(path), file_type="txt",
        paragraphs=paragraphs, heading_indices=headings,
    )


def parse_pdf(path: str | Path) -> ParsedDocument:
    reader = PdfReader(str(path))
    page_texts = []
    for page in reader.pages:
        # pypdf returns proper unicode text (diacritics included) as long
        # as the PDF encodes real text rather than scanned images.
        page_texts.append(page.extract_text() or "")
    raw = _strip_justification_chars("\n\n".join(page_texts))
    paragraphs = _split_paragraphs(raw)
    headings = [i for i, p in enumerate(paragraphs) if _looks_like_heading(p)]
    return ParsedDocument(
        text=raw, source_path=str(path), file_type="pdf",
        paragraphs=paragraphs, heading_indices=headings,
    )


def parse_docx(path: str | Path) -> ParsedDocument:
    doc = DocxDocument(str(path))
    paragraphs: list[str] = []
    headings: list[int] = []
    for para in doc.paragraphs:
        text = _strip_justification_chars(para.text.strip())
        if not text:
            continue
        idx = len(paragraphs)
        paragraphs.append(text)
        # DOCX gives us real structural info via style names -- use it
        # instead of guessing, whenever it's available.
        style_name = (para.style.name or "").lower() if para.style else ""
        if "heading" in style_name or "title" in style_name or _looks_like_heading(text):
            headings.append(idx)
    raw = "\n\n".join(paragraphs)
    return ParsedDocument(
        text=raw, source_path=str(path), file_type="docx",
        paragraphs=paragraphs, heading_indices=headings,
    )


def parse_document(path: str | Path) -> ParsedDocument:
    """Dispatch on file extension. Raises ValueError on unsupported types."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        return parse_pdf(path)
    if ext == ".docx":
        return parse_docx(path)
    if ext in (".txt", ".md"):
        return parse_txt(path)
    raise ValueError(f"Unsupported file type: {ext} (supported: .pdf, .docx, .txt)")
