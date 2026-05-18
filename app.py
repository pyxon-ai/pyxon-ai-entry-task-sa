import os
from pathlib import Path
import pathlib
import streamlit as st
from typing import Any, Dict, List, Optional
import tempfile

groq_api_key = None

# Try loading from Streamlit Secrets first (for Cloud Deployment)
try:
    if "GROQ_API_KEY" in st.secrets:
        groq_api_key = st.secrets["GROQ_API_KEY"]
except Exception:
    pass

# Fallback to local .env if Secrets are not found locally
if not groq_api_key:
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=Path(__file__).parent / ".env")
    groq_api_key = os.getenv("GROQ_API_KEY")

from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq


class DocumentParser:
    """Real document parser using LangChain loaders and RecursiveCharacterTextSplitter."""

    EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    def __init__(self, strategy: str = "auto", chunk_size: int = 1024, chunk_overlap: int = 128):
        self.strategy = strategy
        self.content = ""
        self.chunks: List[Dict[str, Any]] = []
        self.documents = []
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", "。", "。", " ", ""],
        )

    def load_file(self, file_buffer, filename: str) -> str:
        """Load file and return preview content."""
        with tempfile.NamedTemporaryFile(delete=False, suffix=pathlib.Path(filename).suffix) as tmp:
            tmp.write(file_buffer.read())
            tmp_path = tmp.name

        try:
            if filename.lower().endswith(".pdf"):
                loader = PyPDFLoader(tmp_path)
                self.documents = loader.load()
            elif filename.lower().endswith(".docx"):
                loader = Docx2txtLoader(tmp_path)
                self.documents = loader.load()
            else:
                loader = TextLoader(tmp_path, encoding="utf-8")
                self.documents = loader.load()

            content = "\n\n".join([doc.page_content for doc in self.documents])
            return content[:2000] if len(content) > 2000 else content
        finally:
            os.unlink(tmp_path)

    def parse(self, content: str, filename: str = "uploaded_document") -> None:
        """Parse content and create chunks with metadata."""
        self.content = content
        self.chunks = []

        if not self.documents:
            fake_doc = type('obj', (object,), {'page_content': content, 'metadata': {}})()
            self.documents = [fake_doc]

        split_docs = self.text_splitter.split_documents(self.documents)

        for index, doc in enumerate(split_docs):
            chunk_text = doc.page_content.strip()
            if not chunk_text:
                continue

            chunk_metadata = {
                "chunk_id": f"chunk-{index + 1}",
                "source": filename,
                "page_number": doc.metadata.get("page", 1),
                "chunk_type": self.strategy if self.strategy != "auto" else "dynamic",
                "summary": chunk_text[:120] + ("..." if len(chunk_text) > 120 else ""),
                "filename": filename,
            }
            self.chunks.append({"text": chunk_text, "metadata": chunk_metadata})

    def get_chunks(self) -> List[Dict[str, Any]]:
        """Return all chunks."""
        return self.chunks

    def get_preview(self) -> str:
        """Return content preview."""
        return self.content


class RAGSystem:
    """Real RAG system using ChromaDB, HuggingFaceEmbeddings, and ChatGroq."""

    EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    GROQ_MODEL = "llama-3.3-70b-versatile"

    def __init__(self, parser: DocumentParser, persist_dir: str = "./chroma_db"):
        self.parser = parser
        self.persist_dir = persist_dir
        self.vectorstore = None
        self.retriever = None
        self.llm = None
        self.embeddings = HuggingFaceEmbeddings(model_name=self.EMBEDDING_MODEL)
        os.makedirs(self.persist_dir, exist_ok=True)

    def build_vectorstore(self) -> None:
        """Build ChromaDB vectorstore from parsed chunks."""
        if not self.parser.get_chunks():
            raise ValueError("No chunks available. Parse a document first.")

        texts = [chunk["text"] for chunk in self.parser.get_chunks()]
        metadatas = [chunk["metadata"] for chunk in self.parser.get_chunks()]

        self.vectorstore = Chroma.from_texts(
            texts=texts,
            embedding=self.embeddings,
            metadatas=metadatas,
            persist_directory=self.persist_dir,
        )

        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 3})

    def build_llm(self) -> None:
        """Initialize the Groq LLM for manual prompt invocation."""
        global groq_api_key
        if not groq_api_key:
            raise ValueError("GROQ_API_KEY not configured. Please set it in Streamlit Secrets or .env.")

        self.llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            api_key=groq_api_key,
            temperature=0,
        )

    def ask(self, question: str) -> tuple:
        """Answer a question using manual RAG retrieval and direct LLM invocation."""
        if not self.vectorstore or not self.retriever:
            raise ValueError("Vectorstore not initialized. Call build_vectorstore first.")

        if self.llm is None:
            self.build_llm()

        docs = self.retriever.invoke(question)
        context = "\n".join([doc.page_content for doc in docs])

        prompt = (
            "أجب باللغة العربية مع الحفاظ على جميع الحركات والتشكيل. "
            "استخدم فقط السياق التالي ولا تضف معلومات من خارج السياق.\n\n"
            f"السياق:\n{context}\n\n"
            f"السؤال:\n{question}\n\n"
            "الإجابة:"
        )

        response = self.llm.invoke(prompt)
        answer = response.content if hasattr(response, "content") else str(response)
        sources = [doc.metadata.get("source", "Unknown") for doc in docs]
        return answer, sources

    def hybrid_retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Retrieve documents semantically similar to the query."""
        if not self.vectorstore:
            raise ValueError("Vectorstore not initialized.")

        results = self.vectorstore.similarity_search_with_scores(query, k=top_k)
        retrieved = []
        for doc, score in results:
            retrieved.append({
                "chunk_id": doc.metadata.get("chunk_id", "unknown"),
                "text": doc.page_content,
                "metadata": doc.metadata,
                "score": float(score),
            })
        return retrieved


def set_rtl_styles() -> None:
    """Apply RTL CSS for Arabic text support."""
    st.markdown(
        """
        <style>
        html, body, .appview-container, .main, .block-container {
            direction: rtl;
            text-align: right;
        }

        .stTextInput>div>div>input, .stTextArea>div>div>textarea, .stSelectbox>div>div>select {
            direction: rtl;
            text-align: right;
            font-family: "Segoe UI", "Arial", "Tahoma", "Noto Naskh Arabic", sans-serif;
        }

        .stButton>button {
            font-weight: 600;
            font-family: "Segoe UI", "Arial", "Tahoma", "Noto Naskh Arabic", sans-serif;
        }

        .stMarkdown, .stMarkdown p, .stMarkdown ul, .stMarkdown ol {
            direction: rtl;
            text-align: right;
            font-family: "Segoe UI", "Arial", "Tahoma", "Noto Naskh Arabic", sans-serif;
        }

        .stSpinner {
            direction: rtl;
        }

        .harakat {
            font-family: "Segoe UI", "Arial", "Tahoma", "Noto Naskh Arabic", sans-serif;
            font-size: 16px;
            line-height: 1.8;
            letter-spacing: 0.03em;
            unicode-bidi: isolate;
            direction: rtl;
            text-align: right;
        }

        .tab-content {
            direction: rtl;
            text-align: right;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    st.title("🤖 نظام معالجة المستندات الذكي و RAG")
    st.markdown(
        """
        نظام متقدم لتحليل المستندات المدعوم بالذكاء الاصطناعي مع دعم كامل للغة العربية والحفظ في قواعد البيانات المتجهة.
        """
    )


def render_sidebar() -> Dict[str, Any]:
    st.sidebar.header("⚙️ إعدادات المعالجة")
    uploaded_file = st.sidebar.file_uploader(
        "اختر ملفًا (PDF، DOCX، TXT)", type=["pdf", "docx", "txt"]
    )
    strategy = st.sidebar.selectbox(
        "طريقة تقسيم الفقرات",
        ["Auto-detect", "Fixed", "Dynamic"],
        index=0,
    )
    chunk_size = st.sidebar.slider("حجم الفقرة (عدد الأحرف)", 256, 2048, 1024, step=256)
    process_button = st.sidebar.button("🚀 معالجة المستند")

    return {
        "file": uploaded_file,
        "strategy": strategy.lower(),
        "chunk_size": chunk_size,
        "process": process_button,
    }


def show_upload_preview(parser: DocumentParser) -> None:
    st.subheader("📄 عرض المستند")
    preview = parser.get_preview()
    if preview:
        st.markdown(f"<div class='harakat'>{preview[:1500]}</div>", unsafe_allow_html=True)
        if len(preview) > 1500:
            st.info(f"تم عرض أول 1500 حرف من أصل {len(preview)} حرف")
    else:
        st.info("لا يوجد محتوى للعرض حتى الآن. قم بتحميل ملف ومعالجته.")


def show_parser_insights(parser: DocumentParser, rag: RAGSystem) -> None:
    st.subheader("🔍 معلومات التحليل")
    chunks = parser.get_chunks()
    if not chunks:
        st.info("لم يتم تحليل أي مستند بعد.")
        return

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("عدد الفقرات", len(chunks))
    with col2:
        avg_chunk_len = sum(len(c["text"]) for c in chunks) // max(len(chunks), 1)
        st.metric("متوسط طول الفقرة", f"{avg_chunk_len} حرف")
    with col3:
        st.metric("نوع التقسيم", chunks[0]["metadata"]["chunk_type"] if chunks else "N/A")

    st.markdown("### 📋 نماذج من الفقرات")
    for idx, chunk in enumerate(chunks[:3]):
        with st.expander(f"الفقرة {idx + 1} - {chunk['metadata']['chunk_id']}"):
            st.markdown(f"<div class='harakat'>{chunk['text']}</div>", unsafe_allow_html=True)
            st.caption(f"📌 الملخص: {chunk['metadata']['summary']}")

    if rag.vectorstore:
        st.markdown("### 🔎 نتائج البحث الدلالي")
        search_query = st.text_input("أدخل استعلامًا للبحث الدلالي", "")
        if search_query:
            results = rag.hybrid_retrieve(search_query, top_k=2)
            for item in results:
                st.markdown(f"**Score:** {item['score']:.4f}")
                st.markdown(f"<div class='harakat'>{item['text'][:300]}</div>", unsafe_allow_html=True)
                st.write("---")


def show_rag_chat(rag: RAGSystem) -> None:
    st.subheader("💬 محادثة الأسئلة والأجوبة")

    if not rag.vectorstore:
        st.warning("⚠️ الرجاء معالجة مستند أولاً قبل طرح الأسئلة.")
        return

    question = st.text_area("اكتب سؤالك هنا", height=100, placeholder="مثال: ما هو موضوع هذا المستند؟")

    if st.button("🔍 اطلب الإجابة"):
        if not question.strip():
            st.warning("الرجاء إدخال سؤال.")
        else:
            with st.spinner("جاري استرجاع السياق والرد على السؤال..."):
                answer, sources = rag.ask(question)
                st.markdown("### ✅ الإجابة")
                st.markdown(f"<div class='harakat'>{answer}</div>", unsafe_allow_html=True)

                if sources:
                    st.markdown("### 📚 المصادر")
                    for idx, source in enumerate(sources[:2]):
                        with st.expander(f"المصدر {idx + 1}"):
                            st.markdown(f"<div class='harakat'>{source}</div>", unsafe_allow_html=True)
                            st.caption(f"من: {source}")


def main() -> None:
    st.set_page_config(page_title="AI Document Parser & RAG", layout="wide")
    set_rtl_styles()
    render_header()

    sidebar_state = render_sidebar()

    if "parser" not in st.session_state:
        st.session_state.parser = DocumentParser(chunk_size=sidebar_state["chunk_size"])
    if "rag" not in st.session_state:
        st.session_state.rag = RAGSystem(st.session_state.parser)
    if "file_processed" not in st.session_state:
        st.session_state.file_processed = False

    parser: DocumentParser = st.session_state.parser
    rag: RAGSystem = st.session_state.rag

    if sidebar_state["file"]:
        uploaded_file = sidebar_state["file"]
        filename = pathlib.Path(uploaded_file.name).name
        st.session_state.filename = filename

    if sidebar_state["process"]:
        if not sidebar_state["file"]:
            st.error("❌ الرجاء رفع ملف أولاً.")
        else:
            with st.spinner("🔄 جاري معالجة المستند وتقسيمه..."):
                parser.strategy = sidebar_state["strategy"]
                parser.chunk_size = sidebar_state["chunk_size"]
                uploaded_file = sidebar_state["file"]
                filename = pathlib.Path(uploaded_file.name).name

                content = parser.load_file(uploaded_file, filename)
                parser.parse(content, filename=filename)

            with st.spinner("🔄 جاري بناء قاعدة البيانات المتجهة..."):
                rag.build_vectorstore()

            with st.spinner("🔄 جاري تهيئة نموذج الأسئلة والأجوبة..."):
                rag.build_llm()

            st.success("✅ تمت معالجة المستند بنجاح!")
            st.session_state.file_processed = True

    tab1, tab2, tab3 = st.tabs(["📄 عرض المستند", "🔍 معلومات التحليل", "💬 الأسئلة والأجوبة"])

    with tab1:
        show_upload_preview(parser)

    with tab2:
        show_parser_insights(parser, rag)

    with tab3:
        show_rag_chat(rag)


if __name__ == "__main__":
    main()
