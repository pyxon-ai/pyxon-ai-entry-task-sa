import os
import uuid
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from app.parser import get_parser
from app.arabic.arabic_processor import ArabicProcessor
from app.chunker.analyzer import DocumentAnalyzer
from app.chunker.fixed_chunker import FixedChunker
from app.chunker.dynamic_chunker import DynamicChunker
from app.storage.sql_store import SQLStore
from app.storage.vector_store import VectorStore

class RAGPipeline:
    """
    Orchestrates the entire RAG workflow:
    1. Parsing various document formats.
    2. Deciding and applying the optimal chunking strategy.
    3. Dual-storage logging (ChromaDB for vectors, SQLite for metadata).
    4. Querying an LLM utilizing the retrieved context.
    """

    def __init__(self):
        self.sql_store = SQLStore()
        self.vector_store = VectorStore()
        self.analyzer = DocumentAnalyzer()
        self.arabic_processor = ArabicProcessor()
        
        self.llm = None
        
        # DECISION POINT:
        # We read the API key from the environment (.env file loaded by app.py).
        # This avoids exposing credentials in source code while still allowing
        # reviewers to provide their own key via the UI.
        env_key = os.getenv("GOOGLE_API_KEY", "").strip() or os.getenv("GEMINI_API_KEY", "").strip()
        if env_key:
            self.set_api_key(env_key)

    def set_api_key(self, api_key: str):
        """
        Dynamically configures the LLM provider.
        If the key starts with 'gsk_', it uses Groq (Llama 3).
        Otherwise, it defaults to Google Gemini.
        """
        if not api_key or not api_key.strip():
            self.llm = None
            return
            
        key_str = api_key.strip()
        if key_str.startswith("gsk_"):
            self.llm = ChatGroq(
                model_name="llama-3.1-8b-instant",
                groq_api_key=key_str,
                temperature=0.3
            )
        else:
            self.llm = ChatGoogleGenerativeAI(
                model="gemini-1.5-flash",
                google_api_key=key_str,
                temperature=0.3
            )

    def process_document(self, file_path: str):
        """
        End-to-end document processing pipeline.
        
        Args:
            file_path (str): The local path of the uploaded file.
            
        Returns:
            dict: Processing metadata including strategy used and chunk counts.
        """
        parser = get_parser(file_path)
        text = parser.parse(file_path)
        
        # DECISION POINT:
        # Pre-processing text before chunking ensures that formatting anomalies 
        # do not interfere with the splitter logic, while guaranteeing Arabic 
        # diacritics are locked and preserved early in the pipeline.
        text = self.arabic_processor.clean_text(text)
        
        # DECISION POINT: 
        # Collection Isolation was moved to app.py to ensure it only runs once per file upload,
        # preventing Streamlit re-runs from accidentally wiping the database.
        
        strategy = self.analyzer.analyze(text)
        
        if strategy == 'dynamic':
            chunker = DynamicChunker()
        else:
            chunker = FixedChunker()
        
        chunks = chunker.chunk(text)
        
        filename = os.path.basename(file_path)
        doc_id = self.sql_store.add_document(filename, strategy)
        
        chunk_ids = [str(uuid.uuid4()) for _ in chunks]
        metadatas = [{"document_id": doc_id, "filename": filename, "chunk_index": i} for i in range(len(chunks))]
        
        # Dual-Storage: Relational SQL for analytical queries, and VectorDB for semantic similarity.
        for i, c_id in enumerate(chunk_ids):
            self.sql_store.add_chunk(c_id, doc_id, i, chunks[i])
        
        self.vector_store.add_chunks(chunks, chunk_ids, metadatas)
        
        return {
            "strategy": strategy, 
            "chunks_count": len(chunks),
            "sample_chunks": chunks[:3]
        }

    def query(self, user_query: str) -> dict:
        """
        Executes a semantic search against the Vector DB and augments the LLM prompt.
        
        Args:
            user_query (str): The user's question in Arabic.
            
        Returns:
            dict: The LLM's answer and the raw source chunks retrieved.
        """
        relevant_chunks = self.vector_store.search(user_query, top_k=3)
        
        if not relevant_chunks:
            return {"answer": "No relevant information found.", "sources": []}
        
        context = "\n\n".join(relevant_chunks)
        
        if not self.llm:
            # Graceful degradation: No API key configured.
            # System runs in Vector-Search-only mode — returns retrieved context without LLM synthesis.
            return {
                "answer": "⚠️ لم يتم تكوين مفتاح API. يعمل النظام في وضع البحث الدلالي فقط (Vector Search Mode).\n\nيمكنك قراءة السياق المسترجع مباشرةً في الأسفل.",
                "sources": relevant_chunks
            }
        
        prompt = f"""
        أجب على السؤال التالي بناءً على السياق المرفق فقط. 
        إذا لم تكن الإجابة موجودة في السياق، قل "لا أعرف".
        
        السياق:
        {context}
        
        السؤال: {user_query}
        """
        
        try:
            response = self.llm.invoke(prompt)
            answer = response.content
        except Exception as e:
            # Graceful Fallback: If the API key is invalid or out of credits,
            # don't crash the app. Show the real error for debugging.
            error_str = str(e)
            try:
                print(f"[RAGPipeline] LLM error: {error_str}")
            except OSError:
                pass
            answer = f"⚠️ تعذر الاتصال بنموذج Gemini. تفاصيل الخطأ:\n\n```\n{error_str[:500]}\n```\n\n**يمكنك قراءة السياق المسترجع مباشرةً في الأسفل.**"
        
        return {
            "answer": answer,
            "sources": relevant_chunks
        }

    def get_active_provider(self) -> str:
        """
        Dynamically returns the name of the active LLM provider.
        """
        if not self.llm:
            return "None"
        class_name = self.llm.__class__.__name__
        if "Groq" in class_name:
            return "Groq (Llama 3)"
        elif "Google" in class_name:
            return "Google Gemini"
        return "Unknown"
