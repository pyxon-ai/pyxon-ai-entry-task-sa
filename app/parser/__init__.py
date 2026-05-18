import os
# Import os library to handle file paths

from .pdf_parser import PDFParser
# Import PDF parser class

from .docx_parser import DocxParser
# Import Docx parser class

from .txt_parser import TXTParser
# Import TXT parser class

def get_parser(file_path: str):
# Function to select the appropriate parser based on file extension
    
    _, ext = os.path.splitext(file_path)
    # Split file name from extension
    
    ext = ext.lower()
    # Convert extension to lowercase to ensure matching
    
    if ext == '.pdf':
    # If extension is PDF
        return PDFParser()
        # Return PDFParser object
        
    elif ext in ['.doc', '.docx']:
    # If extension is Word
        return DocxParser()
        # Return DocxParser object
        
    elif ext == '.txt':
    # If extension is TXT
        return TXTParser()
        # Return TXTParser object
        
    else:
    # If extension is unsupported
        raise ValueError(f"Unsupported file format: {ext}")
        # Raise an error stating the format is unsupported
