import pytest
import sys
import os

# Ensure the root directory is in the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from app.arabic.arabic_processor import ArabicProcessor

def test_clean_text_preserves_harakat():
    """Verifies that text cleaning successfully preserves Arabic diacritics (Harakat)."""
    processor = ArabicProcessor()
    text = "الذَّكَاءُ الاصْطِنَاعِيُّ مَطْلُوبٌ"
    cleaned = processor.clean_text(text)
    
    # Text should be cleaned (whitespace normalization) but keep diacritics intact
    assert cleaned == "الذَّكَاءُ الاصْطِنَاعِيُّ مَطْلُوبٌ"
    assert "الذَّكَاءُ" in cleaned
    assert "الاصْطِنَاعِيُّ" in cleaned

def test_clean_text_removes_dots():
    """Verifies that repetitive dots (which disrupt embedding quality) are cleaned out."""
    processor = ArabicProcessor()
    text = "الاسم: أحمد....... العمر: 30"
    cleaned = processor.clean_text(text)
    
    assert "......." not in cleaned
    assert cleaned == "الاسم: أحمد العمر: 30"

def test_is_arabic_detector():
    """Verifies the correct classification of text containing Arabic letters or diacritics."""
    processor = ArabicProcessor()
    
    arabic_text = "مرحباً بك في نظام سياق"
    english_text = "Welcome to Siyaq system"
    diacritic_only = "ّ"
    
    assert processor.is_arabic(arabic_text) is True
    assert processor.is_arabic(english_text) is False
    assert processor.is_arabic(diacritic_only) is True
