import pyarabic.araby as araby
import re

class ArabicProcessor:
    """
    Handles Arabic text normalization and validation.
    Designed specifically to preserve Arabic diacritics (Harakat) because maintaining 
    exact phonetic and semantic meaning is critical for high-fidelity vector embeddings.
    """

    @staticmethod
    def clean_text(text: str) -> str:
        """
        Normalizes whitespace without stripping diacritics.
        
        Args:
            text (str): The raw input text.
            
        Returns:
            str: The normalized text with diacritics intact.
        """
        # DECISION POINT:
        # We avoid regex-based punctuation stripping to protect Arabic diacritic unicode blocks.
        # However, we DO explicitly target repetitive dots (e.g., '.......' used in tests/forms)
        # to replace them with a single space. This dramatically reduces token noise and 
        # prevents the embeddings model from calculating useless semantic vectors for dots.
        
        # Replace 2 or more consecutive dots with a single space
        text = re.sub(r'\.{2,}', ' ', text)
        
        # Split by newlines, normalize spaces on each line, and join preserving structure
        lines = [re.sub(r'[ \t\r\f\v]+', ' ', line).strip() for line in text.split('\n')]
        return "\n".join([line for line in lines if line])

    @staticmethod
    def is_arabic(text: str) -> bool:
        """
        Validates if the text contains Arabic unicode ranges.
        
        Args:
            text (str): The input text.
            
        Returns:
            bool: True if Arabic characters are detected.
        """
        # Using pyarabic's native range checker ensures we correctly identify 
        # complex Arabic scripts and isolated diacritic blocks.
        return any(araby.is_arabicrange(char) for char in text)
