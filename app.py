import streamlit as st
import os
import tempfile
from dotenv import load_dotenv
load_dotenv()
from app.rag.rag_pipeline import RAGPipeline

# 1. Visual Identity & Branding
st.set_page_config(page_title="Siyaq AI | Arabic Document Parser", layout="wide", page_icon="🧠")

# 6. RTL Support & Advanced Styling
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Tajawal:wght@400;500;700;800&display=swap');
    @import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,100..700,0..1,-50..200');
    
    html, body, [class*="css"] {
        font-family: 'Tajawal', sans-serif !important;
        direction: rtl;
        text-align: right;
    }
    
    /* Color all Streamlit Material Icons green */
    .material-symbols-rounded {
        font-family: 'Material Symbols Rounded' !important;
        color: #10B981 !important;
        vertical-align: middle;
    }
    
    /* Ensure white text buttons keep their icons white */
    .stButton>button .material-symbols-rounded {
        color: white !important;
    }

    /* Make material icons inside input labels white (the API key icon) */
    label .material-symbols-rounded {
        color: white !important;
    }

    /* Force RTL for markdown elements */
    .stMarkdown, .stText, p, h1, h2, h3, h4, h5, h6 {
        direction: rtl;
        text-align: right;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    .main-header {
        text-align: center;
        background: linear-gradient(135deg, #10B981 0%, #059669 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 4rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
        padding-top: 1rem;
    }
    
    .sub-header {
        text-align: center;
        color: #64748B;
        font-size: 1.3rem;
        font-weight: 500;
        margin-bottom: 2rem;
        direction: ltr !important;
    }
    
    .stFileUploader {
        border: 2px dashed #10B981 !important;
        border-radius: 16px !important;
        padding: 20px;
        background-color: rgba(16, 185, 129, 0.05);
        transition: all 0.3s ease;
    }
    .stFileUploader:hover {
        background-color: rgba(16, 185, 129, 0.1);
    }

    .stButton>button {
        background: linear-gradient(135deg, #10B981, #059669);
        color: white;
        border: none;
        border-radius: 12px;
        font-family: 'Tajawal', sans-serif;
        font-weight: 700;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(16, 185, 129, 0.4);
        color: white;
    }
    
    /* Styling for metric cards */
    div[data-testid="stMetricValue"] {
        font-size: 1.5rem !important;
        color: #10B981;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 1rem !important;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header"><span class="material-symbols-rounded" style="font-size: 3.5rem; vertical-align: middle; margin-left: 10px;">psychology</span> Siyaq AI (سِياق)</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header" style="text-align: center; direction: ltr;">Advanced RAG System for Arabic Content Understanding</div>', unsafe_allow_html=True)
st.markdown('---')

if 'pipeline' not in st.session_state:
    st.session_state.pipeline = RAGPipeline()

# 2. Sidebar Control Panel
with st.sidebar:
    st.markdown('### <span class="material-symbols-rounded" style="font-size: 1.8rem; vertical-align: middle; margin-left: 8px;">settings</span> لوحة التحكم (System Status)', unsafe_allow_html=True)
    
    # السماح للمستخدمين (المراجعين) بإضافة التوكن الخاص بهم (Gemini أو Groq)
    st.markdown('<span class="material-symbols-rounded" style="vertical-align: middle; margin-left: 5px;">key</span> أدخل مفتاح API الخاص بك (Gemini أو Groq):', unsafe_allow_html=True)
    ui_api_key = st.text_input("أدخل مفتاح API", type="password", label_visibility="collapsed")
    
    if ui_api_key:
        st.session_state.pipeline.set_api_key(ui_api_key)
        provider = st.session_state.pipeline.get_active_provider()
        st.success(f"Connected: {provider} (User Key Active)", icon="✅")
    elif st.session_state.pipeline.llm is not None:
        provider = st.session_state.pipeline.get_active_provider()
        st.success(f"Connected: {provider} (Env Key Active)", icon="✅")
    else:
        st.info("Vector Search Mode (No API Key)", icon="🔍")
        st.caption("أضف مفتاح Gemini أو Groq للحصول على إجابات كاملة من النموذج اللغوي. حالياً يعمل النظام بالبحث الدلالي فقط.")
        
    st.markdown("---")
    
    # زر اختبار الاتصال بالـ LLM (Gemini أو Groq)
    if st.button("اختبر الاتصال بالنموذج اللغوي (LLM)", icon=":material/power:", use_container_width=True):
        if st.session_state.pipeline.llm is not None:
            try:
                with st.spinner("جاري فحص الاتصال..."):
                    # استدعاء النموذج اللغوي مباشرة للتحقق من المفتاح
                    test_response = st.session_state.pipeline.llm.invoke("مرحباً، أجب بكلمة واحدة: سياق")
                    st.success("اتصال النموذج سليم ونشط بالكامل!", icon="✅")
                    st.caption(f"الرد: {test_response.content}")
            except Exception as e:
                st.error(f"فشل الاتصال: {str(e)}", icon="❌")
        else:
            st.warning("الرجاء إدخال مفتاح API أولاً لتتمكن من فحص الاتصال.", icon="⚠️")
            
    st.markdown("---")
    st.markdown('### <span class="material-symbols-rounded" style="font-size: 1.8rem; vertical-align: middle; margin-left: 8px;">build</span> Technical Stack', unsafe_allow_html=True)
    st.markdown("""
    - **Parsing**: `PyMuPDF`
    - **Embeddings**: `Multilingual-E5`
    - **Vector DB**: `ChromaDB`
    - **LLM**: `Generative AI`
    """)
    
    st.markdown("---")
    st.markdown('### <span class="material-symbols-rounded" style="font-size: 1.8rem; vertical-align: middle; margin-left: 8px;">database</span> SQL Database Stats', unsafe_allow_html=True)
    # استدعاء الإحصائيات من SQL لإثبات استخدام قاعدة البيانات الهيكلية
    try:
        stats = st.session_state.pipeline.sql_store.get_database_stats()
        st.caption(f"**Total Documents:** {stats['total_documents']}")
        st.caption(f"**Total Chunks:** {stats['total_chunks']}")
        
        if stats['strategies_breakdown']:
            st.caption("**Strategies Used:**")
            for strat, count in stats['strategies_breakdown'].items():
                st.caption(f"- {strat.capitalize()}: {count} docs")
    except Exception as e:
        st.caption("No structured data available yet.")

col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown('### <span class="material-symbols-rounded" style="font-size: 1.8rem; vertical-align: middle; margin-left: 8px;">download</span> 1. رفع ومعالجة المستندات', unsafe_allow_html=True)
    st.markdown("يدعم النظام (PDF, DOCX, TXT) مع استخراج دقيق للنصوص وتحديد ذكي لاستراتيجية التقسيم.")
    
    uploaded_file = st.file_uploader("رفع المستندات", type=["pdf", "docx", "txt"], label_visibility="collapsed")

    if uploaded_file:
        # Check if this is a newly uploaded file to avoid re-processing on every query re-run
        if st.session_state.get('last_uploaded_file') != uploaded_file.name:
            # Clear the old vector database (Collection Isolation)
            st.session_state.pipeline.vector_store.clear()
            st.session_state.last_uploaded_file = uploaded_file.name
            
            with st.spinner("جاري تحليل المحتوى والتقسيم (Processing)..."):
                # Reset file pointer to beginning just in case
                uploaded_file.seek(0)
                with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as temp_file:
                    temp_file.write(uploaded_file.read())
                    temp_path = temp_file.name
                    
                # Process and store the result in session state
                st.session_state.last_result = st.session_state.pipeline.process_document(temp_path)
                os.remove(temp_path)
                
        result = st.session_state.last_result
            
        st.success("تم الفهم والتقسيم بنجاح!", icon="✅")
        
        # 3. Interactive Metrics (The 'Wow' Factor)
        m1, m2, m3 = st.columns(3)
        m1.metric(label="الاستراتيجية (Strategy)", value=result['strategy'].upper())
        m2.metric(label="الأقسام (Chunks)", value=result['chunks_count'])
        m3.metric(label="اللغة (Language)", value="عربي + حركات")
        
        # 4. Transparency & Preview
        with st.expander("معاينة الأقسام (Chunking Preview)", icon=":material/search:"):
            st.markdown("إثبات الحفاظ على التشكيل (Harakat) في عملية التقسيم:")
            for i, chunk in enumerate(result['sample_chunks']):
                st.info(f"**قسم {i+1}:**\n\n{chunk}")

with col2:
    st.markdown('### <span class="material-symbols-rounded" style="font-size: 1.8rem; vertical-align: middle; margin-left: 8px;">smart_toy</span> 2. اسأل (Siyaq AI)', unsafe_allow_html=True)
    st.markdown("اسأل أي شيء حول المستندات وسيقوم نظام RAG باستخراج أدق الإجابات.")
    
    # Guard: only allow queries if a document has been processed in this session
    doc_ready = st.session_state.get('last_uploaded_file') is not None
    
    if not doc_ready:
        st.warning("ارفع مستنداً أولاً من القسم على اليمين، ثم اطرح سؤالك هنا.", icon="⚠️")
    
    query = st.text_input("اطرح سؤالك", placeholder="اطرح سؤالك هنا (مثال: لخص أهم ما ورد في المستند؟)", disabled=not doc_ready, label_visibility="collapsed")
    
    if st.button("اسأل الآن", icon=":material/rocket_launch:", use_container_width=True, disabled=not doc_ready):
        if query:
            with st.spinner("جاري توليد الإجابة من السياق..."):
                response = st.session_state.pipeline.query(query)
                
                # 5. Advanced RAG UI
                st.success("**الإجابة:**\n\n" + response["answer"], icon="💡")
                
                with st.expander("المصادر المسترجعة (Retrieved Sources)", icon=":material/library_books:"):
                    st.markdown("النصوص الدقيقة التي استند عليها الذكاء الاصطناعي (لضمان عدم الهلوسة):")
                    for i, source in enumerate(response["sources"]):
                        st.markdown(f"**مصدر {i+1}:**")
                        st.code(source, language="text")
