# Pull Request draft (not submitted)

> This draft follows the PR description template in the upstream README (commit `84f6fd5`).
> Before the PR is opened, the candidate must replace the two items marked **REQUIRED**. No contact
> detail or URL has been invented. A feature box is ticked only where it was verified end to end.

---

## Summary

An Arabic-first document parser and RAG system.

- **Ingestion:** PDF, DOCX, DOC and TXT files. Arabic text, including harakat, is rebuilt from PDF
  glyph layout.
- **Chunking:** fixed or dynamic chunking is chosen automatically from the document's structure.
- **Storage:** documents and chunks go to SQLite (with FTS5); chunk embeddings go to Qdrant under the
  same ids, with a synchronization health check.
- **Answering:** questions are answered with hybrid retrieval and reranking. Answers come from an
  OpenAI-compatible LLM, or from a no-key local extractive mode, with validated numbered citations.
- **UI:** a Streamlit RTL interface covers upload, analysis, conversation, benchmarks and database
  health.

## Contact Information

📧 Email: `<REQUIRED — to be provided by the candidate>` or 📱 Phone: `<REQUIRED — to be provided by the candidate>`

## Demo Link

🔗 `<REQUIRED — to be added after deployment>`

The app is not deployed yet. `render.yaml` and the `Dockerfile` target a host with ≥ 2 GB RAM. They
run in public-demo mode: per-visitor isolation, upload limits and a request budget. A separate Qdrant
collection is recommended for the demo.

## Features Implemented

- [x] Document parsing (PDF, DOCX, TXT), plus legacy DOC via `antiword`
- [x] Content analysis and chunking strategy selection (structure-based; `auto` picks fixed or dynamic)
- [x] Fixed and dynamic chunking
- [x] Vector DB integration (Qdrant embedded or Cloud; health check: 7 documents, 364 chunks, 0 missing/orphaned/stale vectors)
- [x] SQL DB integration (SQLite + FTS5)
- [x] Arabic language support (normalization, diacritic-insensitive search, RTL UI)
- [x] Arabic diacritics support (harakat preserved in storage and answers; verified against page renders)
- [x] Benchmark suite (retrieval, answers, chunking quality, OCR, performance, memory, scalability)
- [x] RAG integration ready (hybrid retrieval, grounded answers with validated citations)

## Architecture

```mermaid
flowchart LR
    U[Upload PDF/DOCX/DOC/TXT] --> P[Parsers + Arabic glyph-layout reconstruction]
    P --> S[Structure analysis]
    S --> C{Chunking strategy}
    C -->|structured| D[Dynamic, section-aligned]
    C -->|flat| F[Fixed windows + overlap]
    D & F --> SQL[(SQLite + FTS5)]
    D & F --> V[(Qdrant vectors)]
    Q[Question] --> R[Question analysis / intent]
    R --> H[Hybrid: dense + sparse, RRF, rerank]
    SQL --> H
    V --> H
    H --> A[Grounded answer + citation validation]
```

- **Parsing:** `parsers.py` dispatches by extension. `pdf_layout.py` reconstructs Arabic from glyph
  positions. `structure.py` classifies blocks (heading, body, header/footer, front matter).
- **Chunking:** `analysis.py` scores headings, length variation and block structure to choose dynamic
  (section-aligned) or fixed windows. The target is 1,400 characters with overlap. Every chunk keeps
  its page and character provenance.
- **Two-stage processing:** a document is searchable once it is indexed ("ready for retrieval"). The
  optional LLM semantic analysis runs as a separate stage. The UI reports the readiness time, the
  semantic time, the total time and the processing state separately.
- **Retrieval:** dense (Qdrant) and sparse (FTS5 on normalized Arabic) results are fused with RRF,
  then lexically reranked. Causal questions also receive the passages that precede the located
  event.
- **Answering:** sources are passed to the model as untrusted data, and citations are validated
  against the stored text. Unanswerable questions are refused.

**Trade-offs:**
- Writes are SQL-first, with no distributed transaction. Inconsistency is detected by the health
  check.
- The CPU embedding model is small: fast, but weaker on short Arabic queries. Sparse retrieval
  offsets this.
- A lexical reranker is used instead of a cross-encoder, to keep memory low.

## Technologies Used

Python 3.11, Streamlit, PyMuPDF, python-docx, antiword (DOC), SQLite + FTS5, qdrant-client,
sentence-transformers with `paraphrase-multilingual-MiniLM-L12-v2`, an OpenAI-compatible chat API
(tested with `gpt-5.4-mini`), pytest and ruff.

## Benchmark Results

**Setup:**
- Hardware: Intel i7-10750H class, 6 cores, 16 GB RAM, CPU only.
- Benchmarks run on a fresh isolated store (79 items, 12 documents, of which 44 items are
  held-out).
- Full reports: `docs/BENCHMARK_REPORT.md`, `docs/PERFORMANCE_AND_SCALABILITY_REPORT.md` and
  `docs/ARABIC_HARAKAT_COMPLIANCE.md`.

| Area | Result | Sample and limitations |
|---|---|---|
| Retrieval, production 1,400-char chunks (dynamic, hybrid + rerank) | MRR 0.658, Hit@1 0.467, Hit@5 1.000, nDCG@10 0.715 (fixed: MRR 0.554) | n = 15 multi-chunk development items |
| Retrieval, 400-char chunks (all 12 documents) | MRR 0.801, Hit@1 0.724 | n = 58; non-production chunk size |
| Generative answers (`gpt-5.4-mini`) | correctness 0.969, grounded correctness 0.892, citation accuracy 0.917, unanswerable detection 1.000; held-out correctness 1.000 | 79 items; key-term correctness and a lexical groundedness proxy |
| Local extractive answers (no key) | correctness 0.600, citation accuracy 0.924, unanswerable detection 0.909 | 79 items |
| Chunking quality | coverage 1.0, 0 provenance errors on 18 documents | `scripts/chunking_quality.py` |
| Arabic extraction (book PDFs) | CER 0.73 %, DER 1.16 % on held-out pages | 7 pages, one publisher; references not human-verified |
| Ingestion to retrieval readiness (warm, median of 5) | 26-page PDF 2.8 s; 100-page PDF 15.5 s; 11 mixed files 1.7 s | embedding-bound, ~16–17 chunks/s |
| Memory | 1.21 GB RSS after model load; peak 1.38–1.42 GB on a 100-page book | needs a ≥ 2 GB host |
| Query latency and scale | hybrid + rerank p50 41 → 71 ms from 1 to 3,940 vectors; reopen 0.54 s | single user, embedded Qdrant |

## How to Run

```bash
pip install -e ".[dev]"
cp .env.example .env   # optional: SEMANTIC_* for the LLM, QDRANT_URL / QDRANT_API_KEY for Qdrant Cloud
streamlit run app.py
pytest
```

**Docker:**

```bash
docker build -t pyxon-document-rag .
docker run --rm -p 8501:8501 -v pyxon-data:/app/data pyxon-document-rag
```

The image installs `antiword` for DOC support and CPU-only PyTorch. It was built and smoke-tested
with a 2 GB memory limit:
- health check 200;
- an Arabic vocalized DOC sample ingested and answered with citations;
- 799 MiB in use.

## Questions & Assumptions

- Question: Does "DOC" mean legacy Word 97-2003 binary files?
  - Assumption: yes. They are parsed with `antiword`.
- Question: Which LLM provider should the demo use?
  - Assumption: any OpenAI-compatible endpoint configured through environment variables. A local
    extractive mode works without a key.
- Question: Are scanned (image-only) PDFs in scope?
  - Assumption: not by default; such pages are reported as unresolved. OCR engines were evaluated
    separately (`benchmarks/ocr/`).
- Question: Does the deadline in the README (2 February 2026) still apply?
  - Assumption: **to be confirmed with Pyxon AI before submitting.**

## Future Improvements

- A larger, human-verified held-out Arabic retrieval set; ranking at the production chunk size
  currently rests on 15 items.
- A cross-encoder reranker, to close vocabulary gaps such as «وافق» vs «القبول والإذعان».
- Bidi ordering for mixed Arabic/English PDF lines.
- PostgreSQL behind the SQL store interface, and background ingestion, for multi-user deployments.
- Optional RAPTOR or Graph RAG layers.

## Known Limitations

- Mixed-direction (Arabic + English) PDF lines can be reordered incorrectly.
- Central-idea and summary answers are correct but under-cite (grounded correctness 0.25 on 4
  central-idea items).
- In multi-step causal answers, plot steps and direct causes are not always separated; such answers
  are marked `partial_answer`.
- Local extractive mode cannot synthesize: 0/4 on colloquial and central-idea questions.
- Concurrency was not load-tested. The deployment-dependent security checks are listed in
  `docs/SECURITY_REVIEW.md` §4.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
