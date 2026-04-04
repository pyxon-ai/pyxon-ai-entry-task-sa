import pdfplumber
import re

def extract_text(pdf_path):
    with pdfplumber.open(pdf_path) as pdf:
        first_page = pdf.pages[0]
        text = first_page.extract_text()

        if text:
            text = fix_rtl_text(text)  # 👈 apply RTL fix here
            return text
        else:
            return None


def clean_arabic_text(text):
    text = re.sub(r'\s+', ' ', text).strip()
    text = text.replace("أ","ا").replace("آ","ا").replace("إ","ا")
    text = text.replace("ى","ي").replace("ة","ه")
    return text

def fix_rtl_text(text):
    """
    Fix Arabic text direction (PDFs often extract left-to-right).
    """
    lines = text.split('\n')  # split into lines
    rtl_lines = [''.join(reversed(line)) for line in lines]  # reverse each line
    rtl_text = '\n'.join(rtl_lines)  # join back
    
    return rtl_text

def simple_chunk(text, chunk_size=200, overlap=50):
    words = text.split()
    chunks = []
    
    for i in range(0, len(words), chunk_size - overlap):
        chunk = words[i:i + chunk_size]
        chunks.append(" ".join(chunk))
    
    return chunks