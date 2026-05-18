import os
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions


class ChromaStore:
    def __init__(self, persist_directory: str, collection_name: str = "documents", embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.embedding_model = embedding_model

        os.makedirs(self.persist_directory, exist_ok=True)
        self.client = chromadb.Client(Settings(chroma_db_impl="duckdb+parquet", persist_directory=self.persist_directory))
        self.embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=self.embedding_model)
        self.collection = self._get_or_create_collection()

    def _get_or_create_collection(self):
        if self.collection_name in [col.name for col in self.client.list_collections()]:
            return self.client.get_collection(name=self.collection_name, embedding_function=self.embedding_function)
        return self.client.create_collection(name=self.collection_name, embedding_function=self.embedding_function)

    def upsert(self, chunk_ids: List[str], texts: List[str], metadatas: List[Dict[str, Any]]):
        self.collection.upsert(ids=chunk_ids, documents=texts, metadatas=metadatas)

    def search(self, query: str, top_k: int = 5, metadata_filter: Optional[Dict[str, Any]] = None):
        response = self.collection.query(
            query_texts=[query],
            n_results=top_k,
            where=metadata_filter or {},
            include=['documents', 'metadatas', 'distances', 'ids'],
        )
        results = []
        for idx, doc_id in enumerate(response['ids'][0]):
            results.append(
                {
                    'chunk_id': doc_id,
                    'text': response['documents'][0][idx],
                    'metadata': response['metadatas'][0][idx],
                    'distance': response['distances'][0][idx],
                }
            )
        return results

    def persist(self):
        self.client.persist()
