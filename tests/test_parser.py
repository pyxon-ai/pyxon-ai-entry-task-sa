import pytest
import sys
import os
import tempfile
import docx

# Ensure the root directory is in the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from app.parser import get_parser
from app.parser.pdf_parser import PDFParser
from app.parser.docx_parser import DocxParser
from app.parser.txt_parser import TXTParser

def test_parser_factory_routing():
    """Verifies that get_parser correctly routes files based on extension to their corresponding parser classes."""
    pdf_p = get_parser("document.pdf")
    docx_p = get_parser("document.docx")
    doc_p = get_parser("document.doc")
    txt_p = get_parser("document.txt")
    
    assert isinstance(pdf_p, PDFParser)
    assert isinstance(docx_p, DocxParser)
    assert isinstance(doc_p, DocxParser) # Both route to DocxParser
    assert isinstance(txt_p, TXTParser)
    
    with pytest.raises(ValueError):
        get_parser("document.invalid_extension")

def test_txt_parser_reading():
    """Verifies that the TXT parser successfully reads text with full UTF-8 Arabic support."""
    parser = TXTParser()
    sample_content = "نص عربي تجريبي للحركات والتشكيل: الذَّكَاءُ"
    
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', delete=False, suffix='.txt') as temp_f:
        temp_f.write(sample_content)
        temp_path = temp_f.name
        
    try:
        parsed_text = parser.parse(temp_path)
        assert parsed_text == sample_content
    finally:
        os.remove(temp_path)

def test_docx_parser_reading():
    """Verifies that the Word (DOCX) parser successfully extracts paragraph text."""
    parser = DocxParser()
    sample_content = "الذَّكَاءُ الاصْطِنَاعِيُّ هُوَ عِلْمٌ"
    
    with tempfile.NamedTemporaryFile(delete=False, suffix='.docx') as temp_f:
        temp_path = temp_f.name
        
    # Build a simple docx file
    doc = docx.Document()
    doc.add_paragraph(sample_content)
    doc.save(temp_path)
    
    try:
        parsed_text = parser.parse(temp_path)
        assert sample_content in parsed_text
    finally:
        os.remove(temp_path)
