import io

import fitz
from docx import Document

from pyxon_parser.parsers import DocumentParser, UnsupportedDocument


def test_txt_parser_detects_utf8_arabic():
    parsed = DocumentParser().parse("arabic.txt", "نَصٌّ عربيٌّ\n\nفقرة ثانية".encode())
    assert "نَصٌّ" in parsed.text
    assert len(parsed.blocks) == 2


def test_docx_parser_preserves_heading_structure():
    document = Document()
    document.add_heading("عنوان المستند", level=1)
    document.add_paragraph("محتوى المستند بالتشكيلِ")
    stream = io.BytesIO()
    document.save(stream)
    parsed = DocumentParser().parse("sample.docx", stream.getvalue())
    assert parsed.blocks[0].kind == "heading"
    assert "بالتشكيلِ" in parsed.text


def test_unsupported_extension_is_rejected():
    try:
        DocumentParser().parse("payload.exe", b"data")
    except UnsupportedDocument:
        pass
    else:
        raise AssertionError("Expected unsupported extension error")


def test_pdf_parser_retains_repeated_margins_with_structural_labels():
    document = fitz.open()
    for page_number in range(1, 4):
        page = document.new_page()
        page.insert_text((72, 35), "Repeated report header")
        page.insert_text((72, 160), f"Unique body content {page_number}")
        page.insert_text((300, 810), str(page_number))
    content = document.tobytes()
    document.close()

    parsed = DocumentParser().parse("report.pdf", content)

    headers = [block for block in parsed.blocks if block.kind == "header"]
    page_numbers = [block for block in parsed.blocks if block.kind == "page_number"]
    assert len(headers) == 3
    assert len(page_numbers) == 3
    assert "Unique body content 1" in parsed.text


def test_pdf_metadata_keeps_physical_empty_pages_for_citations():
    document = fitz.open()
    document.new_page().insert_text((72, 160), "First physical page")
    document.new_page()
    document.new_page().insert_text((72, 160), "Third physical page")
    content = document.tobytes()
    document.close()

    parsed = DocumentParser().parse("with-empty-page.pdf", content)

    assert parsed.metadata["total_pdf_pages"] == 3
    assert parsed.metadata["pages_with_extracted_text"] == (1, 3)
    assert parsed.metadata["empty_pages"] == (2,)
    assert {block.page for block in parsed.blocks} == {1, 3}
