"""
pipeline.py
End-to-end glue: parse -> chunk (auto strategy) -> embed -> store in
both the vector DB and the SQL DB. This is the single entry point the
demo app and the benchmark suite both call.
"""

from __future__ import annotations

from .parser import parse_document
from .chunker import chunk_document, decide_strategy
from .embeddings import Embedder, get_embedder
from .vector_store import VectorStore
from .sql_store import SqlStore
from .content_analysis import analyze_content


class DocumentPipeline:
    def __init__(self, embedder: Embedder | None = None,
                 persist_dir: str = "./chroma_data",
                 db_path: str = "./metadata.db",
                 generate_fn=None):
        self.embedder = embedder or get_embedder("tfidf")
        self.vector_store = VectorStore(persist_dir=persist_dir)
        self.sql_store = SqlStore(db_path=db_path)
        # Optional: when set, ingest() also asks the LLM to identify the
        # document's actual topic, key concepts, and a summary -- real
        # content understanding, not the structural heuristics
        # decide_strategy() uses. Left unset, ingestion still works
        # exactly as before; this step is additive, not required.
        self.generate_fn = generate_fn

    def ingest(self, file_path: str) -> dict:
        """Parse, chunk, embed, and store a single document. Returns a
        small summary dict useful for logging / the demo UI."""
        doc = parse_document(file_path)
        strategy = decide_strategy(doc)
        chunks = chunk_document(doc, strategy=strategy)

        if not chunks:
            return {"source_path": file_path, "strategy": strategy,
                     "num_chunks": 0, "warning": "No text extracted."}

        texts = [c.text for c in chunks]
        embeddings = self.embedder.embed(texts)

        ids = [c.chunk_id for c in chunks]
        metadatas = [{
            "source_path": c.source_path,
            "strategy": c.strategy,
            "order": c.order,
            "section_title": c.section_title or "",
        } for c in chunks]
        self.vector_store.add_chunks(ids=ids, embeddings=embeddings,
                                       documents=texts, metadatas=metadatas)

        analysis = analyze_content(doc.text, self.generate_fn)

        doc_id = self.sql_store.add_document(
            source_path=file_path, file_type=doc.file_type, strategy=strategy,
            num_paragraphs=len(doc.paragraphs), num_chunks=len(chunks),
            topic=analysis["topic"] if analysis else None,
            key_concepts=analysis["key_concepts"] if analysis else None,
            summary=analysis["summary"] if analysis else None,
        )
        self.sql_store.add_chunks(doc_id, chunks)

        result = {
            "source_path": file_path,
            "document_id": doc_id,
            "strategy": strategy,
            "num_paragraphs": len(doc.paragraphs),
            "num_chunks": len(chunks),
        }
        if analysis:
            result["content_analysis"] = analysis
        return result

    def query(self, query_text: str, top_k: int = 5) -> list[dict]:
        query_embedding = self.embedder.embed([query_text])[0]
        return self.vector_store.query(query_embedding, top_k=top_k)
