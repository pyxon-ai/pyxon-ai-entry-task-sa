<<<<<<< HEAD
# Pyxon AI - Junior Engineer Entry Task

## Overview

Your task is to build an **AI-powered document parser** that intelligently processes documents, understands their content, and prepares them for retrieval-augmented generation (RAG) systems. The parser should support multiple file formats, intelligent chunking strategies, and full Arabic language support including diacritics (harakat).

## Task Requirements

### 1. Document Parser

Create an AI parser that can:

- **Read multiple file formats:**
  - PDF files
  - DOC/DOCX files
  - TXT files

- **Content Understanding:**
  - Analyze and understand the semantic content of documents
  - Identify document structure, topics, and key concepts
  - Determine the most appropriate chunking strategy based on content

- **Intelligent Chunking:**
  - **Fixed chunking:** For uniform documents (e.g., structured reports, forms)
  - **Dynamic chunking:** For documents with varying structure (e.g., books with chapters, mixed content)
  - The parser should automatically decide which strategy to use based on document analysis

- **Storage:**
  - Save processed chunks to a **Vector Database** (for semantic search)
  - Save metadata and structured information to a **SQL Database** (for relational queries)

- **Arabic Language Support:**
  - Full support for Arabic text
  - Support for Arabic diacritics (harakat/tashkeel)
  - Proper handling of Arabic text encoding and directionality

### 2. Benchmark Suite

Create a comprehensive benchmark to test:

- **Retrieval accuracy:** How well the system retrieves relevant chunks for given queries
- **Chunking quality:** Evaluate if chunks maintain semantic coherence
- **Performance metrics:** Speed, memory usage, and scalability
- **Arabic-specific tests:** Verify proper handling of Arabic text and diacritics

### 3. RAG Integration

The parser should be designed to integrate with a RAG system that:
- Connects to LLMs for question answering
- Uses the vector database for semantic retrieval
- Uses the SQL database for structured queries

## Technical Specifications

### Recommended Approaches

Consider implementing advanced RAG techniques:

1. **Graph RAG:** Use knowledge graphs to represent document relationships and improve retrieval
2. **RAPTOR (Recursive Abstractive Processing for Tree-Organized Retrieval):** Implement hierarchical document understanding and chunking
3. **Hybrid Retrieval:** Combine semantic (vector) and keyword-based retrieval

### Reference Material

- [NotebookLM Processing Sources - RAG Discussion](https://www.reddit.com/r/notebooklm/comments/1h1saih/how_is_notebooklm_processing_sources_rag_brute/)
- Research papers on Graph RAG
- RAPTOR implementation techniques

### Technology Stack

**You are free to use any framework, library, or technology stack of your choice.** The following are suggestions only:

- **Document Processing:** PyPDF2, python-docx, or similar libraries
- **NLP/Embeddings:** Transformers, sentence-transformers, or multilingual models
- **Vector DB:** Chroma, Pinecone, Weaviate, or Qdrant
- **SQL DB:** PostgreSQL, SQLite, or MySQL
- **Arabic NLP:** Consider models like CAMeLBERT, AraBERT, or multilingual models with Arabic support

Choose the tools and frameworks that best fit your implementation approach and expertise.

## Deadline

**Submission Deadline:** Monday, February 2nd, 13:00 Amman time.

**Review Timeline:** Code reviews and candidate calls will be conducted on Tuesday, February 3rd.

## Submission Guidelines

### Process

1. **Fork this repository** to your GitHub account
2. **Implement the solution** following the requirements above
3. **Create a working demo** that can be accessed and tested online
4. **Create a Pull Request** with:
   - **Contact Information** (required) - Your email address or phone number for communication
   - **Demo link** (required) - A live, accessible demo to test the implementation
   - Clear description of what was implemented
   - Architecture decisions and trade-offs
   - How to run the code
   - Benchmark results
   - Any limitations or future improvements
   - **Questions & Assumptions** - If you have any questions about the requirements, list them in the PR along with the assumptions you made to proceed

### Important Notes

- **Reply to emails:** After submitting your PR, you will receive an email. Please reply to confirm receipt and availability.
- **Questions:** If you have any questions or ambiguities about the requirements, include them in your PR description along with the assumptions you made to proceed with the implementation.

### PR Description Template

```markdown
## Summary
Brief overview of the implementation

## Contact Information
📧 Email: [your-email@example.com] or 📱 Phone: [your-phone-number] - **REQUIRED**

## Demo Link
🔗 [Link to live demo] - **REQUIRED**

## Features Implemented
- [ ] Document parsing (PDF, DOCX, TXT)
- [ ] Content analysis and chunking strategy selection
- [ ] Fixed and dynamic chunking
- [ ] Vector DB integration
- [ ] SQL DB integration
- [ ] Arabic language support
- [ ] Arabic diacritics support
- [ ] Benchmark suite
- [ ] RAG integration ready

## Architecture
Description of system design and key components

## Technologies Used
List of libraries and frameworks

## Benchmark Results
Key metrics and performance data

## How to Run
Step-by-step instructions

## Questions & Assumptions
If you had any questions about the requirements, list them here along with the assumptions you made:
- Question 1: [Your question]
  - Assumption: [How you proceeded]
- Question 2: [Your question]
  - Assumption: [How you proceeded]

## Future Improvements
Ideas for enhancement
```

**Note:** The demo link is a **mandatory requirement**. It should allow reviewers to test your implementation with sample documents (including Arabic documents with diacritics) and see the chunking and retrieval in action.

## Evaluation Criteria

Your submission will be evaluated on:

1. **Functionality:** All requirements are met
2. **Code Quality:** Clean, maintainable, well-documented code
3. **Arabic Support:** Proper handling of Arabic text and diacritics
4. **Intelligent Chunking:** Effective strategy selection and implementation
5. **Benchmark Quality:** Comprehensive tests and meaningful metrics
6. **Architecture:** Well-designed, scalable solution
7. **Documentation:** Clear README and code comments

## Questions?

If you have any questions about the requirements, please include them in your PR description along with the assumptions you made to proceed with the implementation. This helps us understand your decision-making process.

Good luck! 🚀
=======
# Arabic-Aware Document Intelligence for RAG

An AI-powered document parser that ingests PDFs, DOCX, and TXT files, understands
their structure, chunks them intelligently, and prepares them for retrieval-augmented
generation — with first-class support for Arabic text, including diacritics (harakat/tashkeel).

Most RAG pipelines are built and benchmarked on English text and silently strip or
mangle Arabic diacritics during preprocessing. This project treats Arabic as a
first-class citizen: normalization is diacritics-preserving by default, and the
benchmark suite explicitly measures retrieval quality on diacritized text.

## Live Demo

🔗 https://arabic-rag-app.onrender.com

Hosted on Render's free tier — the service spins down after 15 minutes of
inactivity, so the first request after a period of idle time may take 30–60
seconds to wake up. Subsequent requests are fast.

Uploaded documents and their embeddings are stored on the container's local
filesystem, which is not persistent on the free tier — data may reset after a
period of inactivity or a redeploy. This demo is best explored in a single
session (upload a document, then query it) rather than relied on as permanent
storage. See Deployment below for details.

## Why this exists

Document parsing is the part of a RAG system everyone skips past to get to the "fun"
LLM part — but retrieval quality is bottlenecked by chunk quality, and chunk quality
is bottlenecked by parsing. This project focuses on that unglamorous middle layer:

- **Format-agnostic ingestion** — PDF, DOCX, and TXT through one interface
- **Strategy-aware chunking** — the system inspects a document's structure and
  picks between fixed-size and structure-aware dynamic chunking, rather than
  applying one strategy to every document
- **Dual storage** — embeddings go to a vector store (Chroma) for semantic search,
  structured metadata goes to a relational store (SQLAlchemy, SQLite by default and
  Postgres-compatible) for filtering and analytics queries that vector search
  alone can't answer
- **Arabic-first normalization** — configurable diacritic handling instead of the
  usual silent stripping, plus bidirectional text handling
- **A real benchmark suite** — retrieval precision/recall, chunk coherence, and
  latency, not just "it runs"

## Architecture
                    ┌─────────────────┐
                    │  PDF / DOCX/TXT │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │     Parsers     │
                    └────────┬────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │  Document Analyzer  │
                  └──────────┬──────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │  Chunking Strategy  │
                  └──────────┬──────────┘
                         ┌───┴───┐
                         ▼       ▼
                  ┌──────────┐ ┌──────────┐
                  │  Fixed   │ │ Dynamic  │
                  │ Chunker  │ │ Chunker  │
                  └────┬─────┘ └────┬─────┘
                       │             │
                       └──────┬──────┘
                              ▼
                       ┌────────────┐
                       │ Embeddings │
                       └─────┬──────┘
                             │
                             ▼
                  ┌────────────────────┐
                  │ Chroma Vector Store│
                  └──────────┬─────────┘
                             │
                             │
             ┌───────────────┴───────────────┐
             │                               │
             ▼                               ▼
      ┌─────────────┐                ┌─────────────────┐
      │  SQL Store  │───────────────▶│ Hybrid Retriever│
      └─────────────┘                └────────┬────────┘
                                              │
                                              ▼
                                     ┌─────────────────┐
                                     │  FastAPI RAG    │
                                     │       API       │
                                     └───────┬─────────┘
                                         ┌──┼──┐
                                         ▼  ▼  ▼
                                    /ingest /query /documents

## Chunking strategy selection

The analyzer looks at heading density, paragraph-length variance, and detected
section markers to classify a document as **uniform** (e.g. a form, a structured
report with consistent section lengths) or **structured/mixed** (e.g. a book with
chapters, a document mixing prose and tables). Uniform documents get fast
fixed-size chunking with overlap; structured documents get dynamic chunking that
respects detected boundaries so a chunk doesn't cut a section in half. See
`app/processing/document_analyzer.py` for the heuristics and
`app/processing/chunking.py` for both strategies.

## Arabic handling

`app/processing/arabic_utils.py` implements:
- Unicode-range-based diacritic (tashkeel) detection and optional stripping —
  **preserving by default**, since removing diacritics can change meaning
- Arabic-Indic digit normalization
- Tatweel (kashida) removal (a common OCR/typing artifact, not semantic content)
- Mixed-direction (Arabic/Latin) text-safe chunk boundaries, so a chunk doesn't
  split mid-word across a directionality change

Keyword-based reranking (see Hybrid Retrieval below) also normalizes diacritics
and strips punctuation before comparing tokens, so the keyword-matching layer
benefits from Arabic text the same way it does English — the stored text itself
always stays untouched and fully diacritized.

## Embeddings

Dual embedding backend, selected automatically at runtime based on environment:

- **Local development** — `fastembed` running
  `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (ONNX, fully
  offline, no API key required). Anyone can clone this repo and run it
  immediately with no external service dependency.
- **Hosted deployment** — Cohere's `embed-multilingual-v3.0` via API, enabled
  automatically when `COHERE_API_KEY` is set. Adopted for two reasons: it's
  purpose-built for retrieval (asymmetric query/document encoding), giving
  stronger Arabic retrieval quality than a general-purpose local model, and it
  removes the embedding model's memory footprint from the deployed process
  entirely — solving an out-of-memory issue on Render's free tier.

Both paths share the same retrieval pipeline and vector store; only where the
embedding vector comes from differs. See `app/storage/vector_store.py`.

## Hybrid retrieval

Retrieval combines Chroma's vector similarity with a lightweight keyword-overlap
signal (`app/rag/retriever.py`) — useful for exact-term queries (names, codes,
rare terms) pure embedding similarity can underweight. Query and document tokens
are compared after diacritic normalization and punctuation stripping, so this
holds up consistently across Arabic and English.

## Running it

```bash
docker build -t arabic-rag-app .
docker run -d -p 8000:8000 --env-file .env --name arabic-rag arabic-rag-app
```

This starts the API on `localhost:8000`. Chroma and SQLite both persist to a
local directory inside the container. Interactive API docs: `localhost:8000/docs`.

You'll need a `.env` file (not committed — see `.gitignore`) with:

GROQ_API_KEY=your_key_here
GROQ_MODEL=openai/gpt-oss-120b
COHERE_API_KEY=your_cohere_key # optional — enables hosted embeddings; omit to use local fastembed


> **First run note:** the local embedding model
> (`paraphrase-multilingual-MiniLM-L12-v2` via `fastembed`) is downloaded during
> the Docker build, so it's cached inside the image with no runtime delay. It's
> baked in as a working-out-of-the-box fallback for whenever `COHERE_API_KEY`
> isn't set — in the deployed demo, `COHERE_API_KEY` is set, so this local model
> is present but unused at runtime.

Without Docker:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

### Try it

```bash
# Ingest a document
curl -X POST localhost:8000/ingest -F "file=@sample.pdf"

# Query
curl -X POST localhost:8000/query -H "Content-Type: application/json" \
  -d '{"question": "What are the key findings?", "top_k": 5}'
```

## Deployment

The live demo above is deployed on Render as a single Docker-based web service,
configured declaratively via `render.yaml` at the repo root.

- **Runtime**: `docker` — Render builds directly from the `Dockerfile`
- **Environment variables**: `GROQ_API_KEY`, `GROQ_MODEL`, and `COHERE_API_KEY`
  (all set as secrets in the Render dashboard, never committed)
- **Persistence**: none on the free tier — uploaded documents, Chroma embeddings,
  and SQLite data live on the container's local filesystem and reset on redeploy
  or after extended inactivity. A paid plan with a persistent disk would be a
  straightforward next step if this needed to hold data long-term.
- **Cold starts**: the free tier spins the service down after 15 minutes of
  inactivity; the next request wakes it back up, which takes some tens of seconds

To deploy your own copy: fork the repo, connect it in the Render dashboard via
**New +** → **Blueprint**, and supply your own `GROQ_API_KEY` and
`COHERE_API_KEY` when prompted.

## Benchmarks

```bash
python -m benchmarks.run_benchmark
```

Runs against the small labeled eval set in `benchmarks/data/` (English + Arabic
documents with hand-written queries and relevance judgments), using whichever
embedding backend is active, and reports retrieval quality, chunking quality,
performance, and an Arabic diacritics comparison.

### Results (Cohere-hosted embedding path)

| Metric | Score |
|---|---|
| Precision@3 | 0.33 *(mathematical ceiling for this metric — eval set has exactly one relevant document per query)* |
| Recall@3 | 1.00 |
| MRR | 1.00 |

**Performance**

| | |
|---|---|
| Avg ingest latency | ~440–600 ms/doc |
| Query latency (p50) | ~300–380 ms |
| Peak memory (full benchmark run) | 2.0 MB |

**Arabic: diacritized vs. stripped retrieval**

| Variant | Score |
|---|---|
| Stripped (de-diacritized) | 0.761 |
| Diacritized (original) | 0.481 |

*(Single-query comparison — a larger Arabic query set would give a more
statistically robust gap.)*

### A bug we found and fixed while benchmarking

The hybrid retriever's keyword-overlap scoring originally tokenized on raw
whitespace, so it silently couldn't match plain Arabic queries against
diacritic-preserved stored text (`تسرب` vs. `تَسَرُّبِ` are different strings), and
Arabic punctuation like `؟` stayed glued to the preceding word. This structurally
suppressed the keyword-boost signal for every Arabic query while English queries
benefited normally (0.44–0.63 keyword scores vs. ~0 for Arabic). Normalizing
diacritics and extracting word-boundary tokens before comparison took Arabic
retrieval from one full miss and one near-miss to a perfect Recall@3/MRR of 1.00
across the eval set.

Hybrid keyword scoring still only benefits from exact-token matches — Arabic
retrieval leans more on vector similarity than English does when a query shares
no exact tokens with the source document. Noted here rather than glossed over.

## Project status / roadmap

This implementation covers the core pipeline solidly (parsing, strategy-aware
chunking, dual storage, hybrid retrieval, Arabic normalization, benchmarks). It
does **not** yet implement Graph RAG or RAPTOR-style hierarchical summarization —
both are natural next layers on top of this chunk store and are noted here rather
than half-implemented:

- [ ] RAPTOR-style recursive summarization for multi-level retrieval
- [ ] Graph RAG layer over extracted entities/relations
- [ ] Swap-in for a dedicated Arabic embedding model (e.g. AraBERT/CAMeLBERT)
      behind the same interface, benchmarked against the current models
- [ ] LLM-based topic/key-concept extraction as an input to chunking strategy
      selection, alongside the current structural heuristics (see Questions &
      Assumptions in the PR description)

## Tech stack

FastAPI · modular pipeline (no framework lock-in) · `fastembed` (local
multilingual embeddings) · Cohere `embed-multilingual-v3.0` (hosted embeddings) ·
Groq (LLM answer generation, with an extractive fallback) · Chroma · SQLAlchemy +
SQLite (Postgres-compatible) · `pdfplumber` (font-size-based heading detection),
`python-docx` · Docker · deployed on Render
>>>>>>> main
