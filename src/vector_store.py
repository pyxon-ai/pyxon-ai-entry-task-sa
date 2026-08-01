"""
vector_store.py
Thin wrapper around a persistent Chroma collection. We always pass
pre-computed embeddings in explicitly (rather than letting Chroma call
its own default embedding function) so the vector store stays decoupled
from whichever Embedder backend the pipeline is configured with.
"""

from __future__ import annotations

import chromadb


class VectorStore:
    def __init__(self, persist_dir: str = "./chroma_data", collection_name: str = "documents"):
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, ids: list[str], embeddings: list[list[float]],
                   documents: list[str], metadatas: list[dict]) -> None:
        self._collection.add(
            ids=ids, embeddings=embeddings,
            documents=documents, metadatas=metadatas,
        )

    def query(self, query_embedding: list[float], top_k: int = 5) -> list[dict]:
        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
        )
        hits = []
        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        dists = result.get("distances", [[]])[0]
        for i in range(len(ids)):
            hits.append({
                "id": ids[i],
                "text": docs[i],
                "metadata": metas[i],
                "distance": dists[i],
            })
        return hits

    def count(self) -> int:
        return self._collection.count()

    def reset(self) -> None:
        self._client.delete_collection(self._collection.name)
        self._collection = self._client.get_or_create_collection(
            name="documents", metadata={"hnsw:space": "cosine"},
        )
