"""
embeddings.py
Pluggable embedding backends behind one interface, so the rest of the
pipeline never cares which one is active.

Two backends are provided:

  TfidfEmbedder
    - Pure scikit-learn, no model download, no GPU, works fully offline.
    - Lower semantic quality (bag-of-words, no true cross-lingual
      understanding) but zero external dependencies at inference time.
    - Good default for constrained deployment targets (e.g. a free-tier
      host for the live demo) where pulling a multi-hundred-MB model
      isn't practical or reliable.

  SentenceTransformerEmbedder
    - Uses a multilingual sentence-transformer model
      ("paraphrase-multilingual-mpnet-base-v2") that has meaningful
      Arabic and English coverage in the same embedding space, which
      matters here since queries and documents may mix both languages.
    - Real semantic similarity, at the cost of a model download and a
      heavier runtime dependency (torch).

Trade-off (for the PR write-up): the pipeline defaults to TF-IDF so the
whole system runs anywhere with zero setup friction, and swaps to the
transformer backend with a single constructor argument once the
target environment can support the extra weight.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    dim: int

    def fit(self, texts: list[str]) -> None: ...
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class TfidfEmbedder:
    """Offline, dependency-light embedder built on scikit-learn's
    HashingVectorizer with character n-grams.

    Two deliberate choices here, both worth calling out in the PR:

    1. Character n-grams instead of word n-grams. Arabic word
       segmentation is non-trivial and diacritics change token
       identity, so character n-grams degrade far more gracefully
       across both languages than a word-tokenized vectorizer would.

    2. HashingVectorizer instead of TfidfVectorizer. A *fitted*
       TfidfVectorizer freezes its vocabulary the first time you call
       fit(). In an incremental ingestion pipeline -- documents keep
       arriving after the system is already live -- that means every
       document ingested after the first would be embedded against a
       vocabulary that doesn't know its terms, silently degrading
       retrieval quality with no visible error. HashingVectorizer
       hashes n-grams into a fixed-size space instead of learning a
       vocabulary, so embeddings stay consistent no matter what order
       documents arrive in or what language they're in. The trade-off
       is no true IDF down-weighting of common n-grams -- acceptable
       here since this backend exists as a reliable, zero-dependency
       fallback rather than the primary retrieval-quality path.
    """

    def __init__(self, n_features: int = 4096):
        from sklearn.feature_extraction.text import HashingVectorizer
        self._vectorizer = HashingVectorizer(
            n_features=n_features,
            analyzer="char_wb",
            ngram_range=(2, 4),
            norm="l2",
            alternate_sign=False,
        )
        self.dim = n_features

    def fit(self, texts: list[str]) -> None:
        pass  # stateless by design -- nothing to fit

    def embed(self, texts: list[str]) -> list[list[float]]:
        matrix = self._vectorizer.transform(texts)
        return matrix.toarray().astype(float).tolist()


class SentenceTransformerEmbedder:
    """Multilingual transformer embedder. Requires `sentence-transformers`
    and a one-time model download (~1GB with torch). Not exercised in
    the sandboxed build environment used to write this module (no
    outbound access to the model hub there) -- verify this class with
    a quick smoke test in your own environment before relying on it."""

    MODEL_NAME = "paraphrase-multilingual-mpnet-base-v2"

    def __init__(self, model_name: str | None = None):
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(model_name or self.MODEL_NAME)
        self.dim = self._model.get_sentence_embedding_dimension()

    def fit(self, texts: list[str]) -> None:
        pass  # pretrained model, nothing to fit

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return np.asarray(vectors).astype(float).tolist()


def get_embedder(kind: str = "tfidf") -> Embedder:
    if kind == "tfidf":
        return TfidfEmbedder()
    if kind == "transformer":
        return SentenceTransformerEmbedder()
    raise ValueError(f"Unknown embedder kind: {kind!r} (use 'tfidf' or 'transformer')")
