from __future__ import annotations

import json
import logging
import re

from .arabic import normalize_for_search
from .embeddings import MultilingualEmbedder
from .models import RetrievalResult
from .storage import SQLStore, VectorStore

LOGGER = logging.getLogger("pyxon.retrieval")

_QUERY_STOP = {
    "ما",
    "ماذا",
    "من",
    "هو",
    "هي",
    "في",
    "عن",
    "على",
    "الى",
    "كيف",
    "لماذا",
    "متى",
    "اين",
    "اسم",
    "مرة",
    "اخرى",
    "the",
    "a",
    "an",
    "what",
    "who",
    "where",
    "when",
    "why",
    "how",
    "was",
    "were",
    "is",
    "are",
    "do",
    "does",
    "did",
    "of",
    "for",
    "to",
    "in",
    "on",
    "and",
    "or",
    "work",
    "together",
}


def _term_variants(term: str) -> tuple[str, ...]:
    variants = {term}
    if len(term) >= 4 and term.endswith("ة"):
        variants.add(term[:-1] + "ه")
    elif len(term) >= 4 and term.endswith("ه"):
        variants.add(term[:-1] + "ة")
    if re.fullmatch(r"[a-z]+", term):
        for suffix in ("ing", "ed", "es", "s"):
            if term.endswith(suffix) and len(term) - len(suffix) >= 4:
                variants.add(term[: -len(suffix)])
    return tuple(sorted(variants))


def _query_groups(query: str) -> tuple[tuple[str, ...], ...]:
    normalized = normalize_for_search(query)
    tokens = re.findall(r"[A-Za-z0-9_ء-ي]+", normalized)
    return tuple(
        _term_variants(token) for token in tokens if len(token) >= 2 and token not in _QUERY_STOP
    )


class HybridRetriever:
    def __init__(
        self,
        sql: SQLStore,
        vectors: VectorStore,
        embedder: MultilingualEmbedder,
        rrf_k: int = 60,
    ) -> None:
        self.sql = sql
        self.vectors = vectors
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.last_trace: dict = {}

    def search(
        self,
        query: str,
        limit: int = 5,
        candidate_limit: int = 20,
        document_id: str | None = None,
        strategy: str = "hybrid",
        rerank: bool = False,
    ) -> list[RetrievalResult]:
        if not query.strip():
            return []
        dense = (
            self.vectors.search(
                self.embedder.query(query), candidate_limit, document_id=document_id
            )
            if document_id
            else self.vectors.search(self.embedder.query(query), candidate_limit)
        )
        query_groups = _query_groups(query)
        sparse_query = " ".join(
            variant for group in query_groups for variant in group
        ) or normalize_for_search(query)
        sparse = self.sql.sparse_search(sparse_query, candidate_limit, document_id=document_id)
        if strategy not in {"hybrid", "dense", "sparse"}:
            raise ValueError(f"Unsupported retrieval strategy: {strategy}")
        if strategy == "dense":
            sparse = []
        elif strategy == "sparse":
            dense = []
        # Qdrant errors propagate (no silent fallback). An *empty* dense result is not an
        # error, though: it silently turns "hybrid" into lexical-only, so it is traced.
        dense_degraded = strategy != "sparse" and not dense
        if dense_degraded:
            LOGGER.warning(
                "Dense retrieval returned no vectors (document=%s); results are lexical only",
                document_id,
            )
        self.last_trace = {
            "dense_hits": len(dense),
            "sparse_hits": len(sparse),
            "dense_degraded": dense_degraded,
        }
        dense_ranks = {chunk_id: rank for rank, (chunk_id, _) in enumerate(dense, start=1)}
        sparse_ranks = {chunk_id: rank for rank, (chunk_id, _) in enumerate(sparse, start=1)}
        dense_scores = dict(dense)
        sparse_scores = dict(sparse)
        candidates = set(dense_ranks) | set(sparse_ranks)
        scores = {
            chunk_id: (1 / (self.rrf_k + dense_ranks[chunk_id]) if chunk_id in dense_ranks else 0)
            + (1 / (self.rrf_k + sparse_ranks[chunk_id]) if chunk_id in sparse_ranks else 0)
            for chunk_id in candidates
        }
        preordered = sorted(scores, key=scores.get, reverse=True)
        rows = self.sql.chunks_by_ids(preordered)
        rerank_scores: dict[str, float] = {}
        if rerank:

            def rerank_score(chunk_id: str) -> tuple[float, float]:
                text = normalize_for_search(rows[chunk_id]["text"]) if chunk_id in rows else ""
                coverage = (
                    sum(any(variant in text for variant in group) for group in query_groups)
                    / len(query_groups)
                    if query_groups
                    else 0.0
                )
                rerank_scores[chunk_id] = coverage
                return coverage, scores[chunk_id]

            preordered.sort(key=rerank_score, reverse=True)
        ordered = preordered[:limit]
        return [
            RetrievalResult(
                chunk_id=chunk_id,
                document_id=rows[chunk_id]["document_id"],
                text=rows[chunk_id]["text"],
                score=scores[chunk_id],
                dense_rank=dense_ranks.get(chunk_id),
                sparse_rank=sparse_ranks.get(chunk_id),
                metadata={
                    **json.loads(rows[chunk_id]["metadata"]),
                    "page_start": rows[chunk_id]["page_start"],
                    "page_end": rows[chunk_id]["page_end"],
                    "section": rows[chunk_id]["section"],
                    "document_name": rows[chunk_id]["document_name"],
                    "dense_score": dense_scores.get(chunk_id),
                    "sparse_score": sparse_scores.get(chunk_id),
                    "fusion_score": scores[chunk_id],
                    "rerank_score": rerank_scores.get(chunk_id),
                },
            )
            for chunk_id in ordered
            if chunk_id in rows
        ]
