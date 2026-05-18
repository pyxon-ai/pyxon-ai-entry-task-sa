from typing import Any, Dict, List, Optional

from .chroma_store import ChromaStore
from .sqlite_store import SQLiteStore


class StorageManager:
    def __init__(self, vector_config: Dict[str, Any], sql_config: Dict[str, Any]):
        self.vector_store = ChromaStore(**vector_config)
        self.sql_store = SQLiteStore(**sql_config)

    def persist_chunks(
        self,
        document_id: str,
        filename: str,
        chunks: List[Dict[str, Any]],
    ) -> None:
        chunk_ids = []
        texts = []
        metadatas = []
        records = []

        for chunk in chunks:
            chunk_id = f"{document_id}-{chunk['metadata'].get('chunk_index', 0)}"
            chunk_ids.append(chunk_id)
            texts.append(chunk["text"])
            metadata = {
                "filename": filename,
                "document_id": document_id,
                "chunk_id": chunk_id,
                "chunk_index": chunk["metadata"].get("chunk_index"),
                "source": chunk["metadata"].get("source"),
                "page_number": chunk["metadata"].get("page_number"),
                "chunk_type": chunk["metadata"].get("chunk_type"),
                **chunk["metadata"],
            }
            metadatas.append(metadata)
            records.append(
                {
                    "chunk_id": chunk_id,
                    "document_id": document_id,
                    "filename": filename,
                    "created_at": chunk.get("created_at"),
                    "chunk_text": chunk["text"],
                    "summary": chunk.get("summary", ""),
                    "metadata": metadata,
                }
            )

        self.vector_store.upsert(chunk_ids=chunk_ids, texts=texts, metadatas=metadatas)
        self.sql_store.insert_chunks(records)
        self.vector_store.persist()

    def hybrid_search(
        self,
        query: str,
        metadata_filters: Optional[Dict[str, Any]] = None,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        chunk_ids = []
        if metadata_filters:
            chunk_ids = self.sql_store.filter_chunk_ids(metadata_filters)
            if not chunk_ids:
                return []

        metadata_filter = None
        if chunk_ids:
            metadata_filter = {"chunk_id": {"$in": chunk_ids}}

        vector_results = self.vector_store.search(query=query, top_k=top_k, metadata_filter=metadata_filter)
        final_results = []

        if metadata_filters and not chunk_ids:
            # If metadata filters were not structured enough for SQL chunk selection,
            # fallback to metadata-aware SQL search and combine with vector results.
            metadata_candidates = self.sql_store.search_metadata(query, top_k=top_k)
            vector_results = vector_results[:top_k]
            final_results = [
                {**item, "sql_metadata": next((row for row in metadata_candidates if row["chunk_id"] == item["chunk_id"]), None)}
                for item in vector_results
            ]
            return final_results

        for item in vector_results:
            final_results.append(
                {
                    "chunk_id": item["chunk_id"],
                    "text": item["text"],
                    "metadata": item["metadata"],
                    "distance": item["distance"],
                }
            )

        return final_results

    def get_context_from_results(self, results: List[Dict[str, Any]], max_characters: int = 2000) -> str:
        context_pieces = []
        current_len = 0
        for item in results:
            snippet = item["text"].strip()
            if not snippet:
                continue
            if current_len + len(snippet) > max_characters:
                break
            context_pieces.append(snippet)
            current_len += len(snippet)
        return "\n\n".join(context_pieces)
