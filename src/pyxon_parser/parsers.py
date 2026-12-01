from __future__ import annotations

import hashlib
import io
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from charset_normalizer import from_bytes

from .arabic import normalize_for_display, normalize_for_search
from .extraction import AdaptivePageExtractor, NativePage, provider_from_environment
from .models import ParsedDocument, TextBlock
from .pdf_layout import (
    Line,
    brackets_shape_encoded,
    group_blocks,
    mark_stream_convention,
    mirror_brackets,
    page_clusters,
    page_lines,
)
from .structure import classify_document


def attach_page_spans(blocks: list[TextBlock], metadata: dict) -> list[TextBlock]:
    """Record where each block sits in its page's stored display text.

    The page text is the blocks of that page joined by newlines, exactly as
    stored in ``document_pages.display_text``; spans are offsets into it, so
    ``page_text[start:end] == block.text`` holds by construction.
    """
    offsets: dict[int, int] = {}
    page_texts: dict[int, list[str]] = {}
    result = []
    for block in blocks:
        if block.page is None:
            result.append(block)
            continue
        start = offsets.get(block.page, 0)
        end = start + len(block.text)
        offsets[block.page] = end + 1
        page_texts.setdefault(block.page, []).append(block.text)
        result.append(
            TextBlock(
                text=block.text,
                page=block.page,
                order=block.order,
                kind=block.kind,
                raw_text=block.raw_text,
                retrieval_text=block.retrieval_text,
                metadata={
                    **block.metadata,
                    "source_spans": (
                        {"page": block.page, "start": start, "end": end, "field": "display_text"},
                    ),
                },
            )
        )
    for page, texts in page_texts.items():
        record = metadata.get("page_extractions", {}).get(page)
        if record is not None:
            page_text = "\n".join(texts)
            record["selected_display_text"] = page_text
            record["normalized_retrieval_text"] = normalize_for_search(page_text)
    return result


def _antiword_paragraphs(text: str) -> list[str]:
    """Undo antiword's fixed-width layout: rejoin wrapped lines and drop alignment padding.

    Paragraphs are separated by blank lines; table rows (``|cell|cell|``) keep their
    line breaks so each row stays readable.
    """
    paragraphs = []
    for part in text.split("\n\n"):
        lines = [line.strip() for line in part.split("\n") if line.strip()]
        if not lines:
            continue
        if all(line.startswith("|") for line in lines):
            paragraphs.append("\n".join(lines))
        else:
            paragraphs.append(" ".join(lines))
    return paragraphs


class UnsupportedDocument(ValueError):
    pass


class DocumentParser:
    supported_extensions = {".pdf", ".doc", ".docx", ".txt"}

    def __init__(
        self,
        adaptive_pdf: AdaptivePageExtractor | None = None,
        extraction_mode: str | None = None,
    ) -> None:
        self.adaptive_pdf = adaptive_pdf or AdaptivePageExtractor(provider_from_environment())
        self.extraction_mode = extraction_mode

    def parse(
        self,
        name: str,
        content: bytes,
        *,
        force_ocr_pages: tuple[int, ...] = (),
        extraction_mode: str | None = None,
    ) -> ParsedDocument:
        started = time.perf_counter()
        extension = Path(name).suffix.lower()
        if extension not in self.supported_extensions:
            raise UnsupportedDocument(f"Unsupported extension: {extension}")
        if not content:
            raise ValueError("The uploaded document is empty")
        if extension == ".pdf":
            native_pages, metadata = self.native_pdf_pages(content)
            blocks, metadata = self.adaptive_pdf.improve_pdf(
                content,
                native_pages,
                metadata,
                force_ocr_pages=force_ocr_pages,
                mode=extraction_mode or self.extraction_mode,
            )
            media_type = "application/pdf"
        else:
            parser = {".doc": self._doc, ".docx": self._docx, ".txt": self._txt}[extension]
            blocks, media_type = parser(content)
            metadata = {}
        metadata["parsing_duration_ms"] = (time.perf_counter() - started) * 1000
        cleaned = [
            TextBlock(
                text=normalize_for_display(block.text),
                page=block.page,
                order=i,
                kind=block.kind,
                raw_text=block.raw_text if block.raw_text is not None else block.text,
                retrieval_text=normalize_for_search(block.text),
                metadata=block.metadata,
            )
            for i, block in enumerate(blocks)
            if block.text.strip()
        ]
        if not cleaned:
            raise ValueError("No extractable text was found in the document")
        cleaned = attach_page_spans(cleaned, metadata)
        return ParsedDocument(
            name=Path(name).name,
            media_type=media_type,
            blocks=cleaned,
            sha256=hashlib.sha256(content).hexdigest(),
            metadata=metadata,
        )

    @staticmethod
    def _txt(content: bytes) -> tuple[list[TextBlock], str]:
        match = from_bytes(content).best()
        text = str(match) if match is not None else content.decode("utf-8", errors="replace")
        paragraphs = [TextBlock(part) for part in text.replace("\r\n", "\n").split("\n\n")]
        return paragraphs, "text/plain"

    @staticmethod
    def native_pdf_pages(content: bytes) -> tuple[list[NativePage], dict]:
        """Glyph-level native extraction with layout classification for every page."""
        import fitz

        pages: list[NativePage] = []
        failed_pages: list[int] = []
        image_only_pages: list[int] = []
        blank_pages: list[int] = []
        with fitz.open(stream=content, filetype="pdf") as document:
            total_pages = document.page_count
            # MuPDF rebuilt a broken cross-reference table: the file is damaged or
            # truncated, so part of the content may be missing.
            repaired = bool(document.is_repaired)
            all_clusters: list[list] = []
            glyph_stats: dict = {}
            timings: list[float] = []
            for page_number, page in enumerate(document, start=1):
                started = time.perf_counter()
                try:
                    all_clusters.append(page_clusters(page, glyph_stats))
                except (RuntimeError, ValueError, KeyError, IndexError):
                    all_clusters.append([])
                    failed_pages.append(page_number)
                timings.append((time.perf_counter() - started) * 1000)
            convention = mark_stream_convention(all_clusters)
            all_lines: list[list[Line]] = []
            for page_number, (page, clusters) in enumerate(
                zip(document, all_clusters, strict=True), start=1
            ):
                started = time.perf_counter()
                try:
                    all_lines.append(page_lines(page, clusters=clusters, convention=convention))
                except (RuntimeError, ValueError, KeyError, IndexError):
                    all_lines.append([])
                    if page_number not in failed_pages:
                        failed_pages.append(page_number)
                timings[page_number - 1] += (time.perf_counter() - started) * 1000
            mirrored = brackets_shape_encoded([line for lines in all_lines for line in lines])
            if mirrored:
                for lines in all_lines:
                    for line in lines:
                        if line.rtl:
                            line.text = mirror_brackets(line.text)
            layout = [
                group_blocks(lines, page.rect.width)
                for lines, page in zip(all_lines, document, strict=True)
            ]
            images = [[tuple(info["bbox"]) for info in page.get_image_info()] for page in document]
            classified = classify_document(
                layout,
                [page.rect.height for page in document],
                images,
                page_widths=[page.rect.width for page in document],
            )
            for page_number, page in enumerate(document, start=1):
                page_blocks = [
                    TextBlock(
                        text=item.block.text,
                        page=page_number,
                        kind=item.kind,
                        metadata={
                            "physical_page": page_number,
                            "bbox": tuple(round(v, 2) for v in item.block.bbox),
                            "line_bboxes": tuple(
                                tuple(round(v, 2) for v in (ln.x0, ln.y0, ln.x1, ln.y1))
                                for ln in item.block.lines
                            ),
                            "font_size": round(item.block.size, 2),
                            "bold_ratio": round(item.block.bold_ratio, 2),
                            "structural_category": item.kind,
                            "classification_reasons": item.reasons,
                        },
                    )
                    for item in classified[page_number - 1]
                ]
                if not page_blocks and page_number not in failed_pages:
                    (image_only_pages if images[page_number - 1] else blank_pages).append(
                        page_number
                    )
                pages.append(
                    NativePage(
                        page_number=page_number,
                        raw_native_text=page.get_text("text"),
                        blocks=page_blocks,
                        has_images=bool(images[page_number - 1]),
                        elapsed_ms=timings[page_number - 1],
                    )
                )
        metadata = {
            "total_pdf_pages": total_pages,
            "pages_with_extracted_text": tuple(p.page_number for p in pages if p.blocks),
            "empty_pages": tuple(
                p.page_number for p in pages if not p.blocks and p.page_number not in failed_pages
            ),
            "failed_pages": tuple(failed_pages),
            "ocr_candidate_pages": tuple(image_only_pages),
            "blank_pages": tuple(blank_pages),
            "layout": {
                "native_engine": "native-glyph-layout",
                "bracket_glyphs_shape_encoded": mirrored,
                "mark_stream_convention": convention,
                **glyph_stats,
            },
            "repaired_damaged_file": repaired,
            "warnings": (
                ("ملف PDF تالف أو مقتطع وأُصلح جزئيًا؛ قد يكون جزء من المحتوى مفقودًا.",)
                if repaired
                else ()
            ),
            "diagnostics": {
                "info": (),
                "warning": (
                    ("ملف PDF تالف أو مقتطع وأُصلح جزئيًا؛ قد يكون جزء من المحتوى مفقودًا.",)
                    if repaired
                    else ()
                ),
                "error": tuple(f"تعذر استخراج نص الصفحة {page}." for page in failed_pages),
            },
        }
        return pages, metadata

    @staticmethod
    def _docx(content: bytes) -> tuple[list[TextBlock], str]:
        from docx import Document
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        document = Document(io.BytesIO(content))
        blocks: list[TextBlock] = []
        # Walk the body in document order so tables stay where they appear.
        for item in document.iter_inner_content():
            if isinstance(item, Paragraph):
                text = item.text.strip()
                if text:
                    style = (item.style.name or "").lower() if item.style else ""
                    kind = "heading" if style.startswith("heading") else "paragraph"
                    blocks.append(TextBlock(text=text, kind=kind))
            elif isinstance(item, Table):
                rows = [" | ".join(cell.text.strip() for cell in row.cells) for row in item.rows]
                text = "\n".join(row for row in rows if row.strip(" |"))
                if text:
                    blocks.append(TextBlock(text=text, kind="table"))
        return blocks, "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

    @staticmethod
    def _doc(content: bytes) -> tuple[list[TextBlock], str]:
        executable = shutil.which("antiword")
        if not executable:
            raise RuntimeError(
                "Legacy .doc parsing requires the 'antiword' binary. "
                "Use the provided Docker image or install antiword."
            )
        # The file must be closed before antiword opens it: on Windows an open
        # NamedTemporaryFile cannot be read by another process.
        with tempfile.TemporaryDirectory(prefix="pyxon_doc_") as folder:
            path = Path(folder) / "upload.doc"
            path.write_bytes(content)
            process = subprocess.run(
                # Explicit UTF-8 mapping: without it antiword follows the locale and
                # prints Arabic as '?' under C/POSIX locales.
                [executable, "-m", "UTF-8.txt", str(path)],
                capture_output=True,
                check=False,
                timeout=30,
            )
        if process.returncode != 0:
            raise ValueError(process.stderr.decode("utf-8", errors="replace").strip())
        text = process.stdout.decode("utf-8", errors="replace").replace("\r\n", "\n")
        return [TextBlock(part) for part in _antiword_paragraphs(text)], "application/msword"
