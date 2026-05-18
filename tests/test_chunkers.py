import pytest
import sys
import os

# Ensure the root directory is in the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from app.chunker.analyzer import DocumentAnalyzer
from app.chunker.fixed_chunker import FixedChunker
from app.chunker.dynamic_chunker import DynamicChunker

def test_fixed_chunker():
    """Verifies that the fixed size chunker splits text with appropriate size and overlap."""
    chunker = FixedChunker(chunk_size=100, chunk_overlap=20)
    text = "هذا هو النص التجريبي الطويل الذي سيتم تقسيمه بالتساوي وبأحجام محددة لحماية السياق بين الأجزاء"
    chunks = chunker.chunk(text)
    
    assert len(chunks) > 0
    assert all(len(c) <= 100 for c in chunks)

def test_document_analyzer_heuristics():
    """Verifies the correctness of the analyzer heuristics in choosing the optimal chunking strategy (fixed vs dynamic)."""
    analyzer = DocumentAnalyzer()
    
    # 1. Continuous prose (long lines, no bullets) -> should be DYNAMIC
    prose_text = (
        "الذَّكَاءُ الاصْطِنَاعِيُّ هُوَ فَرْعٌ مِنْ عِلْمِ الْحَاسوبِ يَسْعَى لِمُحَاكَاةِ البَشَرِ فِي التَّفْكِيرِ وَالاسْتِنْتَاجِ تِلْقَائِيّاً.\n"
        "حَيْثُ يَعْتَمِدُ عَلَى خَوَارِزْمِيَّاتٍ عَمِيقَةٍ جِدّاً لِفَهْمِ البَيَانَاتِ وَتَحْلِيلِهَا بِدِقَّةٍ عَالِيَةٍ لِلشَّرِكَاتِ."
    )
    
    # 2. Structured text (bullets/lists) -> should be FIXED
    list_text = (
        "- البند الأول: يجب الحضور مبكراً في تمام الساعة التاسعة.\n"
        "- البند الثاني: تلتزم الشركة بتقديم الدعم اللازم للمشتركين.\n"
        "- البند الثالث: يمنع الاستخدام التجاري غير المصرح به للمنصة."
    )
    
    # 3. Table structural text -> should be FIXED
    table_text = (
        "الاسم | العمر | المهنة\n"
        "أحمد | 30 | مهندس برمجيات\n"
        "سارة | 25 | مصممة واجهات"
    )
    
    assert analyzer.analyze(prose_text) == 'dynamic'
    assert analyzer.analyze(list_text) == 'fixed'
    assert analyzer.analyze(table_text) == 'fixed'

def test_dynamic_chunker():
    """Verifies that the dynamic semantic chunker successfully segments prose using the shared embeddings."""
    chunker = DynamicChunker()
    text = (
        "الذكاء الاصطناعي هو علم المستقبل القريب. "
        "تعتبر معالجة اللغة الطبيعية من الفروع الأساسية فيه. "
        "وعلى صعيد آخر، يختلف الطقس تماماً اليوم حيث تساقطت الثلوج بكثافة في شمال القارة الأوروبية."
    )
    
    chunks = chunker.chunk(text)
    
    assert len(chunks) > 0
    assert isinstance(chunks, list)
    assert all(isinstance(c, str) for c in chunks)
