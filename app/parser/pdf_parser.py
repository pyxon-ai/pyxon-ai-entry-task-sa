import fitz  # PyMuPDF
import re

class PDFParser:
    """
    Parser for PDF documents.
    Extracts raw text from PDF files using PyMuPDF (fitz) and applies clean-up
    to resolve potential ligatures/shaping character extraction anomalies (e.g. DŽ/ symbols).
    """

    def parse(self, file_path: str) -> str:
        text = ""
        with fitz.open(file_path) as doc:
            for page in doc:
                text += page.get_text() + "\n"
                
        # Remove null bytes and non-printable control characters (e.g. \x00, \x06) to prevent rendering boxes
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', text)
        
        # Clean up shaping control character anomalies (e.g. Ǆ, ǁ, ƾ) to get pristine Arabic
        text = text.replace("\u01c2\u0628", "لا") # Replace ǂب with لا
        text = text.replace("\u01c4", "ل")      # Replace Ǆ with ل
        text = text.replace("\u01c5", "ل")      # Replace ǅ with ل
        text = text.replace("\u01c6", "ل")      # Replace ǆ with ل
        text = text.replace("\u01c1", "ل")      # Replace ǁ with ل
        text = text.replace("\u01be", "لا")     # Replace ƾ with لا (Lam-Alef)
        text = text.replace("\u01c2", "ل")      # Replace ǂ with ل
        text = text.replace("\u0594", "")       # Remove Hebrew accent mark artifact
        text = text.replace("\u0640", "")       # Remove tatweel/kashida characters
        
        # Strip replacement characters (like \ufffd)
        text = text.replace('\ufffd', '')
        
        return text
