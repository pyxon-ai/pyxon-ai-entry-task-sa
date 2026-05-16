import re
from typing import List, Optional

from sentence_transformers import SentenceTransformer


class ArabicTextProcessor:
    """Utility class for Arabic text normalization and multilingual embeddings."""

    ARABIC_DIACRITICS_PATTERN = re.compile(r"[\u064B-\u0652\u0670\u06D6-\u06ED]")
    WHITESPACE_PATTERN = re.compile(r"\s+")
    RTL_MARKER = "\u200F"
    LTR_MARKER = "\u200E"

    PUNCTUATION_NORMALIZATION = str.maketrans({
        "،": ",",
        "؟": "?",
        "؛": ";",
        "«": '"',
        "»": '"',
        "ـ": "",
    })

    DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or self.DEFAULT_MODEL
        self._model: Optional[SentenceTransformer] = None

    @staticmethod
    def strip_diacritics(text: str) -> str:
        """Remove Arabic diacritics while preserving base letters."""
        return ArabicTextProcessor.ARABIC_DIACRITICS_PATTERN.sub("", text)

    @staticmethod
    def normalize_whitespace(text: str) -> str:
        """Collapse whitespace and normalize newlines."""
        return ArabicTextProcessor.WHITESPACE_PATTERN.sub(" ", text).strip()

    @staticmethod
    def normalize_punctuation(text: str) -> str:
        """Normalize common Arabic punctuation to standard ASCII equivalents."""
        return text.translate(ArabicTextProcessor.PUNCTUATION_NORMALIZATION)

    def normalize(self, text: str, preserve_diacritics: bool = True) -> str:
        """Normalize Arabic text while optionally preserving diacritics."""
        normalized = text
        normalized = self.normalize_whitespace(normalized)
        normalized = self.normalize_punctuation(normalized)

        if not preserve_diacritics:
            normalized = self.strip_diacritics(normalized)

        return normalized

    def prepare_for_embedding(self, text: str, preserve_diacritics: bool = False) -> str:
        """Prepare text for embedding. Default removes diacritics for model stability."""
        return self.normalize(text, preserve_diacritics=preserve_diacritics)

    def prepare_for_arabic_test(self, text: str) -> str:
        """Prepare text for Arabic-specific tests while preserving diacritics."""
        return self.normalize(text, preserve_diacritics=True)

    def prepare_for_llm(self, text: str, preserve_diacritics: bool = True) -> str:
        """Wrap Arabic text in RTL markers to preserve directionality for LLM chunks."""
        normalized = self.normalize(text, preserve_diacritics=preserve_diacritics)
        return f"{self.RTL_MARKER}{normalized}{self.RTL_MARKER}"

    def load_embedding_model(self, model_name: Optional[str] = None) -> SentenceTransformer:
        """Load a multilingual embedding model that supports Arabic."""
        name = model_name or self.model_name
        self._model = SentenceTransformer(name)
        return self._model

    def embed(self, texts: List[str], model_name: Optional[str] = None) -> List[List[float]]:
        """Encode a list of texts into embeddings using a multilingual model."""
        if self._model is None:
            self.load_embedding_model(model_name=model_name)

        return self._model.encode(texts, convert_to_numpy=False, show_progress_bar=False)
