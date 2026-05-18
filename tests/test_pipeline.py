import pytest
import sys
import os
import tempfile

# Ensure the root directory is in the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from app.rag.rag_pipeline import RAGPipeline

def test_rag_pipeline_end_to_end():
    """Verifies that the integrated RAG pipeline (document parser, chunker, vector store, and search query) works end-to-end without errors."""
    pipeline = RAGPipeline()
    # Ensure vector store is isolated
    pipeline.vector_store.clear()
    
    sample_text = (
        "الذَّكَاءُ الاصْطِنَاعِيُّ هُوَ فَرْعٌ مِنْ عِلْمِ الْحَاسُوبِ.\n"
        "يَهْدِفُ هَذَا المَشْرُوعُ إِلَى بِنَاءِ نِظَامِ ذَكَاءٍ اصْطِنَاعِيٍّ لِتَحْلِيلِ المُسْتَنَدَاتِ العَرَبِيَّةِ بِمُنْتَهَى الدِّقَّةِ."
    )
    
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', delete=False, suffix='.txt') as temp_f:
        temp_f.write(sample_text)
        temp_path = temp_f.name
        
    try:
        # 1. Test Document ingestion
        result = pipeline.process_document(temp_path)
        
        assert "strategy" in result
        assert result["chunks_count"] > 0
        assert result["strategy"] == "dynamic" # Prose should be dynamic
        
        # 2. Test semantic query
        query_text = "ما هو الهدف من المشروع?"
        response = pipeline.query(query_text)
        
        assert "answer" in response
        assert "sources" in response
        assert len(response["sources"]) > 0
        assert "المَشْرُوعُ" in response["sources"][0]
        
    finally:
        os.remove(temp_path)
