from __future__ import annotations

import os
from functools import cached_property

import numpy as np


class MultilingualEmbedder:
    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )

    @cached_property
    def model(self):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(self.model_name)

    @property
    def dimension(self) -> int:
        getter = getattr(
            self.model,
            "get_embedding_dimension",
            self.model.get_sentence_embedding_dimension,
        )
        return int(getter())

    def documents(self, texts: list[str]) -> np.ndarray:
        encoder = getattr(self.model, "encode_document", self.model.encode)
        formatted = self._format_documents(texts)
        return np.asarray(
            encoder(formatted, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )

    def query(self, text: str) -> np.ndarray:
        encoder = getattr(self.model, "encode_query", self.model.encode)
        formatted = self._format_query(text)
        return np.asarray(
            encoder([formatted], normalize_embeddings=True, show_progress_bar=False)[0],
            dtype=np.float32,
        )

    def token_count(self, text: str) -> int:
        tokenizer = getattr(self.model, "tokenizer", None)
        if tokenizer is None:
            return len(text.split())
        return len(tokenizer.encode(text, add_special_tokens=False))

    def _format_documents(self, texts: list[str]) -> list[str]:
        if "multilingual-e5" in self.model_name.casefold():
            return [f"passage: {text}" for text in texts]
        return texts

    def _format_query(self, text: str) -> str:
        if "multilingual-e5" in self.model_name.casefold():
            return f"query: {text}"
        return text
