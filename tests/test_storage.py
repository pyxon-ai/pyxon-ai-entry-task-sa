import pytest
import sys
import os
import tempfile

# Ensure the root directory is in the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from app.storage.sql_store import SQLStore
from app.storage.vector_store import VectorStore

def test_sql_store_workflow():
    """Verifies SQL metadata store database migrations, document registration, chunk archiving, full-text SQL search, and database statistics."""
    with tempfile.NamedTemporaryFile(suffix='.db') as temp_db:
        db_path = f"sqlite:///{temp_db.name}"
        store = SQLStore(db_path=db_path)
        
        # 1. Add document
        doc_id = store.add_document("arabic_prose.txt", "dynamic")
        assert doc_id == 1
        
        # 2. Add chunk with text
        chunk_text = "الذَّكَاءُ الاصْطِنَاعِيُّ هُوَ عِلْمٌ"
        store.add_chunk("uuid-chunk-1", doc_id, 0, chunk_text)
        
        # 3. Retrieve stats
        stats = store.get_database_stats()
        assert stats["total_documents"] == 1
        assert stats["total_chunks"] == 1
        assert stats["strategies_breakdown"]["dynamic"] == 1
        
        # 4. Search text relational query
        sql_search_results = store.search_chunks_sql("الذَّكَاءُ")
        assert len(sql_search_results) == 1
        assert sql_search_results[0]["text"] == chunk_text
        assert sql_search_results[0]["document_id"] == doc_id
        
        # Test negative search
        empty_search = store.search_chunks_sql("كلمة غير موجودة")
        assert len(empty_search) == 0

def test_vector_store_workflow():
    """Verifies that vector database (ChromaDB) successfully persists, counts, and performs semantic searches utilizing shared multilingual embeddings."""
    with tempfile.TemporaryDirectory() as temp_dir:
        vector_db = VectorStore(persist_directory=temp_dir)
        vector_db.clear()
        
        chunks = [
            "الذَّكَاءُ الاصْطِنَاعِيُّ هُوَ فَرْعٌ مِنْ عِلْمِ الْحَاسوبِ",
            "تَعَلُّمُ الآلَةِ هُوَ رَكِيزَةٌ أَسَاسِيَّةٌ فِي التَّطْوِيرِ التِّقْنِيِّ",
            "هذا مجرد سطر عشوائي آخر للتجربة البرمجية"
        ]
        chunk_ids = ["chunk-1", "chunk-2", "chunk-3"]
        metadatas = [{"document_id": 1}, {"document_id": 1}, {"document_id": 1}]
        
        vector_db.add_chunks(chunks, chunk_ids, metadatas)
        
        assert vector_db.count() == 3
        
        # Semantic search without diacritics -> should retrieve chunk 1
        query = "ما هو الذكاء الاصطناعي؟"
        results = vector_db.search(query, top_k=1)
        
        assert len(results) == 1
        assert "الذَّكَاءُ الاصْطِنَاعِيُّ" in results[0]
