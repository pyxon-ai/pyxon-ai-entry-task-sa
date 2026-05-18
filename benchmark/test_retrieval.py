import pytest
import tempfile
import os
import sys

# Ensure root paths can be imported
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.rag.rag_pipeline import RAGPipeline
from benchmark.metrics import calculate_recall
# Import libraries for testing

def test_arabic_retrieval_with_diacritics():
# Function to test retrieval of Arabic texts with diacritics
    
    pipeline = RAGPipeline()
    # Create pipeline object
    
    sample_text = """
    الذَّكَاءُ الاصْطِنَاعِيُّ هُوَ فَرْعٌ مِنْ عِلْمِ الْحَاسُوبِ.
    يَهْدِفُ إِلَى بِنَاءِ آلاتٍ قَادِرَةٍ عَلَى التَّفْكِيرِ.
    تَعَلُّمُ الآلَةِ هُوَ جُزْءٌ مِنَ الذَّكَاءِ الاصْطِنَاعِيِّ.
    """
    # Arabic sample text with diacritics
    
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', delete=False, suffix='.txt') as temp_file:
        temp_file.write(sample_text)
        temp_path = temp_file.name
        # Save text to a temporary file for testing
        
    pipeline.process_document(temp_path)
    # Process, chunk, and store the test document
    
    query = "ما هو الذكاء الاصطناعي؟"
    # Query without diacritics to test semantic embedding strength
    
    response = pipeline.query(query)
    # Call search function
    
    recall = calculate_recall(response["sources"], "الذَّكَاءُ الاصْطِنَاعِيُّ")
    # Calculate retrieval recall
    
    os.remove(temp_path)
    # Delete temporary file
    
    assert recall == 1.0, "Failed to retrieve the correct Arabic chunk with diacritics"
    # Assert that retrieval was successful
