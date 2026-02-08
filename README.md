## Summary
A high-performance Arabic RAG system featuring hybrid search (dense + BM25), intelligent chunking, and full diacritics support. Built for accuracy and scalability.
## Contact Information
📧 Email: [agsaeed03@gmail.com] 📱 Phone:[+966 580641801]

## Demo Link
🔗 [https://pyxon-rag-production-2433.up.railway.app/]

## Features Implemented
- [x] Document parsing (PDF, DOCX, TXT)
- [x] Content analysis and chunking strategy selection
- [x] Fixed and dynamic chunking
- [x] Vector DB integration
- [x] SQL DB integration
- [x] Arabic language support
- [x] Arabic diacritics support
- [x] Benchmark suite
- [x] RAG integration ready

## Architecture and Technologies used
**Frontend**: React 19 + Vite + Tailwind
**Backend**: FastAPI + Python 3.11
**Storage**: Milvus (Vectors) + Supabase (Metadata/SQL)
**Pipeline**:
1. **Upload**: Parse (PyMuPDF)
2. **Process**: Intelligent Chunking -> Embed (Jina v4) -> Store (Milvus)
3. **Query**: Hybrid Search (Dense + BM25) -> Rerank (BGE-M3) -> LLM (GPT-4o-mini)


### Why Milvus?
Per the evaluation criteria prioritizing **scalability**, I selected **Milvus** (Zilliz Cloud) as the vector database. Milvus is architected specifically for massive-scale vector search, offering superior throughput and lower latency compared to general-purpose databases like pgvector. Its separate storage and compute scaling ensures the system remains performant as the document corpus grows into the millions, making it the ideal choice for a production-grade RAG system.

### Why Jina v4 Embeddings?
I chose **jina-embeddings-v4** because it consistently ranks as the **top-performing model** for Arabic retrieval. According to the [Navid-AI Arabic RAG Leaderboard](https://huggingface.co/spaces/Navid-AI/The-Arabic-RAG-Leaderboard), it achieves the highest average score across multiple Arabic benchmarks, handling the nuances of the language and its morphology far better than multilingual alternatives like OpenAI's text-embedding-3.

## Benchmark Results

![RAGAS Benchmark Results](https://raw.githubusercontent.com/abdulsalamgs/pyxon-ai-entry-task-sa/pr-submission/frontend/public/ragas_results.png)

Key metrics and performance data from our comprehensive RAG evaluation using RAGAS framework.

## How to Run
### Backend
```bash
cd backend
uv sync
uv run uvicorn app.main:app --reload
```

### Frontend
```bash
cd frontend
pnpm install
pnpm dev
```
