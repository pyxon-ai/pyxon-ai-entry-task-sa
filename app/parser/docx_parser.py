import docx
# Import python-docx library to read Word (DOCX) files

class DocxParser:
# Define the class for extracting text from Word files

    def parse(self, file_path: str) -> str:
    # Function to extract text from the file path
        
        doc = docx.Document(file_path)
        # Open the Word document using the provided path
        
        text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
        # Extract text from each paragraph and join them with newlines
        
        return text
        # Return the final text
