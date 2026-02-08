import io
import logging

logger = logging.getLogger(__name__)


async def extract_text(file_bytes: bytes, file_type: str) -> str:
    file_type = file_type.lower().strip(".")

    if file_type == "pdf":
        return _extract_pdf(file_bytes)
    elif file_type == "docx":
        return _extract_docx(file_bytes)
    elif file_type == "txt":
        return _extract_txt(file_bytes)
    else:
        raise ValueError(f"Unsupported file type: {file_type}")


def _extract_pdf(file_bytes: bytes) -> str:
    import pymupdf
    import pymupdf4llm

    doc = pymupdf.Document(stream=file_bytes, filetype="pdf")
    md_text = pymupdf4llm.to_markdown(doc)
    doc.close()

    if not md_text or not md_text.strip():
        logger.warning("PDF extraction returned empty text")
        return ""

    return md_text.strip()


def _extract_docx(file_bytes: bytes) -> str:
    from docx import Document

    doc = Document(io.BytesIO(file_bytes))
    paragraphs = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            paragraphs.append(text)

    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(
                cell.text.strip() for cell in row.cells if cell.text.strip()
            )
            if row_text:
                paragraphs.append(row_text)

    return "\n\n".join(paragraphs)


def _extract_txt(file_bytes: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "windows-1256", "iso-8859-6", "cp1256"):
        try:
            return file_bytes.decode(encoding).strip()
        except (UnicodeDecodeError, LookupError):
            continue

    return file_bytes.decode("utf-8", errors="replace").strip()
