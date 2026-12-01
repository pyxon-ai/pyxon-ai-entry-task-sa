# Pyxon AI — Arabic-aware Document Parser for RAG

An end-to-end document ingestion and hybrid retrieval system for PDF, legacy DOC, DOCX, and TXT files. It preserves Arabic text with diacritics, automatically selects fixed or structure-aware dynamic chunking, stores relational data in SQLite and embeddings in Qdrant, and exposes the pipeline through an online-ready Streamlit demo.

## Highlights

- **Faithful Arabic PDF text:** glyph-level reconstruction repairs reversed ligatures, merged words and displaced harakat in born-digital Arabic PDFs, with optional local Nuqta OCR and an adaptive per-page quality gate ([report](docs/ARABIC_EXTRACTION_REPORT.md)).
- **Four formats:** PyMuPDF for PDF, python-docx for DOCX, encoding-aware TXT, and `antiword` for legacy DOC.
- **Explainable chunking:** analysis measures headings, paragraph variation, tables, and length, then records its fixed/dynamic decision and reasons.
- **Arabic and harakat:** the original extracted text is preserved. A separate NFKC search copy converts Arabic Presentation Forms found in PDFs, removes harakat/tatweel, and normalizes common alef variants so vocalized and unvocalized queries both work.
- **Two stores:** Qdrant for dense vectors; SQLite for relational metadata and FTS5 BM25 search.
- **Hybrid retrieval:** dense and sparse candidates are fused with Reciprocal Rank Fusion (RRF).
- **Benchmark:** Precision@K, Recall@K, MRR, nDCG@K, latency, peak memory, and chunk-boundary quality, including Arabic-diacritic cases.
- **RAG-ready:** results include document, page/section metadata, component ranks, and fused score for downstream cited generation.
- **Deep semantic analysis:** an optional OpenAI-compatible model classifies the document, analyzes every section, merges equivalent ideas, rejects entities/noise, and produces grounded themes with verified evidence, real page references, and a central idea.
- **Grounded RAG answers:** retrieval can return a direct answer with numbered source citations; without a chat model it falls back to the strongest matching sentence.
- **Arabic-first product UI:** professional RTL ingestion, conversation, and evaluation views with responsive design tokens, compact metrics, conversation history, document selection, supporting-reference cards, and localized system states.
- **Calibrated local answering:** question-type and entity-aware extraction for who/where/when/why/how/how-many questions, including explicit abstention when the retrieved evidence does not answer the question.

## Architecture

```mermaid
flowchart TD
    U[Upload: PDF / DOC / DOCX / TXT] --> P[Parser<br/>PDF glyph layout + quality gate, optional page OCR<br/>DOCX in reading order, DOC via antiword, TXT charset detection]
    P --> A[Content analysis<br/>language, headings, length variation, tables]
    A --> R{Strategy router}
    R -->|uniform text| F[Fixed chunks<br/>sentence boundaries + overlap]
    R -->|headings / variable sections| D[Dynamic chunks<br/>section-aligned, short units merged]
    F --> S[(SQLite<br/>documents, pages, chunks, FTS5,<br/>semantic-analysis cache)]
    D --> S
    S --> E[Multilingual embeddings<br/>vectors reused when chunks are unchanged]
    E --> Q[(Qdrant<br/>embedded or Cloud, point id = chunk id)]
    Q --> READY([Ready for retrieval])
    READY -.->|stage 2, optional LLM| SA[Document-wide semantic analysis<br/>parallel section map, reduce, evidence validation;<br/>cached by content + model + prompt]

    Q2[Question] --> I[Intent router<br/>factual, causal, multi-hop, summary, ...]
    I --> H[Hybrid retrieval<br/>Qdrant dense + FTS5 BM25, RRF, lexical rerank]
    S --> H
    Q --> H
    H -->|causal + LLM| X[Preceding-context expansion<br/>passages before the located event]
    H --> G[Grounded answer<br/>LLM with numbered sources, or local extractive]
    X --> G
    G --> V[Citation validation against stored text] --> OUT([Answer + citations + pages])
```

Stage 1 (extraction to vector indexing) makes the document searchable. Stage 2, the optional
document-wide LLM analysis, runs afterwards as its own visible step. The UI reports the time to
retrieval readiness, the semantic-analysis time and the total separately.

The chunking decision does not require an LLM call. It is fast, private, inexpensive, reproducible, and explainable. An LLM classifier can later implement the same analyzer interface if corpus benchmarks justify it.

## Quick start

Python 3.11 or 3.12 is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -e ".[dev]"
streamlit run app.py
```

The first run downloads the configured multilingual model. Qdrant defaults to persistent embedded mode and SQLite to `data/pyxon.db`; no external service or API key is required.

Open <http://localhost:8501>, upload files, inspect the chosen strategy, and query in Arabic or English. Inputs are provided in `samples/` (Arabic vocalized story as PDF/DOC/DOCX, English PDF/DOCX, mixed Arabic-English DOCX, TXT); the upload tab can also analyze them directly.

### Legacy DOC support

Binary `.doc` requires `antiword`, installed by the Docker image. On Ubuntu/Debian:

```bash
sudo apt-get install antiword
```

Without it, the UI returns an explicit dependency error instead of silently mis-parsing the file.

## Docker and deployment

```bash
docker build -t pyxon-document-rag .
docker run --rm -p 8501:8501 -v pyxon-data:/app/data pyxon-document-rag
```

**Live demo: not deployed yet.** No public URL exists; deployment waits for approval of the hosting
configuration. The demo needs a 2 GB instance (RSS ≈ 1.2–1.5 GB while indexing) and should use its
own Qdrant collection or cluster, not the one holding private documents.

`render.yaml` deploys the image on Render. At scale, set `QDRANT_URL` and `QDRANT_API_KEY` for remote Qdrant; SQLite can be replaced with PostgreSQL behind the store interface.

### Public demo mode

Set `DEMO_MODE=1` for a shared deployment: each visitor sees only their own uploads plus the
bundled samples (also in the health tab) and can delete only their own uploads, OCR is limited
to native extraction, and model requests paid with the server key are capped per session
(`DEMO_MAX_SERVER_LLM_CALLS`) and per rolling 24 hours across all visitors
(`DEMO_MAX_SERVER_LLM_CALLS_PER_DAY`). Both caps count actual HTTP requests and are checked
before each request, so a long document cannot overshoot them; afterwards the app falls back to
the local extractive mode. The Docker image bakes in the embedding model and
hides Streamlit tracebacks. `render.yaml` uses the 2 GB `standard` plan: the process needs about
1.2 GB after loading the model and peaked at 1.36 GB while indexing (see below); 512 MB is not enough.

Chunk sizing is configurable with `CHUNK_TARGET_CHARS` / `CHUNK_OVERLAP_CHARS` / `CHUNK_MIN_CHARS`
(defaults 1400 / 180 / 360; invalid combinations fail at start-up).

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `EMBEDDING_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Multilingual local embeddings |
| `SQLITE_PATH` | `data/pyxon.db` | Metadata and FTS5 database |
| `QDRANT_PATH` | `data/qdrant` | Embedded Qdrant persistence |
| `QDRANT_URL` | unset | Remote Qdrant endpoint |
| `QDRANT_API_KEY` | unset | Remote Qdrant credential |
| `SEMANTIC_MODEL` | unset | Enables deep semantic analysis with the selected chat model |
| `SEMANTIC_BASE_URL` | `https://api.openai.com/v1` | Any OpenAI-compatible API base URL |
| `SEMANTIC_API_KEY` | unset | Provider API key; `OPENAI_API_KEY` is also accepted |
| `EXTRACTION_MODE` | `auto` | `native`, `ocr`, `auto` or `compare` (see below) |
| `OCR_PROVIDER` | `native` | `native`, `nuqta` (0.8B), `nuqta-4b`, `paddle`, `falcon`, `qari`, or `mistral` |
| `OCR_DEVICE` | `auto` | OCR inference device (`cpu`, `auto`, or `cuda:0`) |
| `OCR_DPI` | `300` | Page rendering resolution: 200, 250 or 300 (300 chosen on the development pages) |
| `MISTRAL_API_KEY` | unset | Optional remote OCR credential; never required by the basic parser |

For the rich Arabic analysis shown in the demo, configure a model before starting Streamlit:

```bash
SEMANTIC_MODEL=your-model-name
SEMANTIC_BASE_URL=https://your-provider.example/v1
SEMANTIC_API_KEY=your-secret-key
```

For a local Ollama server exposing its OpenAI-compatible API:

```env
SEMANTIC_MODEL=qwen2.5:7b
SEMANTIC_BASE_URL=http://127.0.0.1:11434/v1
SEMANTIC_API_KEY=
```

Arabic quality and latency depend on the selected model and hardware. Use the sidebar connection
test, then evaluate the model against the included Arabic regression cases before relying on its
semantic concepts.

OpenAI, Groq, OpenRouter, Gemini's OpenAI-compatible endpoint, LM Studio, and similar providers can be selected without changing the code. If these variables are unset or the provider fails, the app returns local concepts with supporting excerpts instead of failing document ingestion.

Long documents use a map-reduce semantic pass over all generated chunks. `SEMANTIC_SECTION_CHARS` controls the approximate characters sent in each map request (default `16000`). Evidence returned by a model is accepted only when it can be matched verbatim to a stored chunk; page references are derived from chunk metadata and are never accepted from model output.

The optional model supplies grounded semantic concepts, abstractive summaries, central ideas,
content-aware question suggestions, multi-passage synthesis, and natural Arabic answers. Runtime
answer citations are validated again against stored source spans before they are returned. If the
model is disabled or unavailable, local extractive retrieval, answering, abstention, and summaries
remain available without an external API.

The executed downstream evaluation, raw before/after results, methodology, storage audit, and
remaining limitations are documented in
[`docs/RAG_EVALUATION_REPORT.md`](docs/RAG_EVALUATION_REPORT.md). Run it with:

```bash
python -m pyxon_parser.rag_evaluation --cases benchmarks/rag_cases.json --output benchmarks/rag_results.json
```

The conversation page distinguishes **الوضع الاستخراجي المحلي** from **وضع الإجابات التوليدية**. Local mode never claims generative reasoning: it validates the requested entity and expected answer type before selecting a sentence. If evidence is insufficient, it abstains instead of returning the nearest unrelated passage.

## Adaptive Arabic PDF extraction

Full analysis, measurements and limitations: [`docs/ARABIC_EXTRACTION_REPORT.md`](docs/ARABIC_EXTRACTION_REPORT.md).

### Root cause of the corrupted Arabic

The affected books (Aspose/iTextSharp output) draw glyphs in *visual* left-to-right order, with
**no space glyphs** (words are separated only by 3–4 pt gaps), zero-width harakat emitted just
before their base, and multi-letter ligature glyphs (`ير`, `ين`, `لا`) whose ToUnicode string is
already in logical order. Generic extraction reverses the stream code point by code point, which
reverses the inside of every ligature (`كبيرة` → `كبِريَة`), loses gaps below its space heuristic
(`تنجومنْأَخطارِ`), pushes word-final harakat onto the next word, and the old display normalizer
then inserted spaces through NFKC of isolated-haraka presentation forms. No OCR ever ran (the
provider defaulted to `native`), and regex-only structure detection limited to pages ≤ 2 turned
the publisher address on page 4 into the section heading of every chunk.

### Pipeline

1. **Native glyph layout** (`pdf_layout.py`): PyMuPDF `get_texttrace()` glyph clusters are kept
   intact, marks are attached by the document's learned mark-stream convention plus geometry,
   lam-alef ligature marks are resolved orthographically, words come from gaps, and lines are
   reordered with a simplified Unicode bidi algorithm (numbers and Latin keep LTR order).
   Shape-encoded brackets are detected per document. No dictionary and no book text is used.
2. **Quality gate** (`extraction.TextQualityGate`): linguistic signals, not only invalid
   characters: word-initial harakat, orthographic violations (two vowels on one letter, vowel on a
   non-wasl bare alef), single-letter and over-long tokens, unmapped glyphs. On the four books it
   flags 154/154 pages of the legacy stored text and 164/164 raw PyMuPDF pages, and 0/164
   glyph-layout pages.
3. **Modes** (`EXTRACTION_MODE`): `native`, `ocr` (OCR every page, including born-digital PDFs),
   `auto` (OCR pages that fail the gate or have no text layer) and `compare` (run every configured
   engine and keep all candidates). Each page stores `raw_native_text`,
   `reconstructed_native_text`, `raw_ocr_text`, `selected_display_text` and
   `normalized_retrieval_text`, plus engine, model, timing, gate signals, cross-engine agreement,
   selection/fallback reason and an `unresolved` flag. OCR text inherits the native block layout
   through alignment, so kinds and bounding boxes survive.
4. **Structure** (`structure.py`): font size relative to the body size, boldness, position,
   repetition across pages, numbering and front-matter position classify cover, book title,
   publisher metadata, copyright, contents, chapter/section headings, chapter subtitles, body,
   dialogue, captions, headers, footers and page numbers.
5. **Chunks with exact provenance** (`chunking.py`, `provenance.py`): sections come only from
   classified headings, margins are excluded, front matter forms separate chunks, and every chunk
   stores `page_start`, `page_end`, `source_pages`, `block_kinds` and `source_spans` that are
   character offsets into the stored page `display_text`. Each ingest validates spans, page bounds,
   page coverage and, for PDFs, the letters inside each block's bounding box on the physical page.

### OCR engines

| Engine | Status in this repository |
|---|---|
| Native glyph layout | default; ~75 ms/page on CPU |
| [Nuqta OCR 0.8B](https://huggingface.co/SalahALHaismawi/Nuqta-Arabic-OCR-0.8B) (`nuqta-ocr`, Apache-2.0) | **executed and benchmarked** on CPU; `pip install -e ".[ocr-nuqta]"`, `OCR_PROVIDER=nuqta` |
| Nuqta OCR 4B | adapter only; not executed (needs a GPU with ≥ 10 GB; the test machine has 6 GB) |
| PaddleOCR, Falcon OCR, Qari OCR | adapters only; not executed or benchmarked |
| Mistral OCR | optional paid remote adapter; not executed |

Models load lazily on the first page that needs them. Install only the extra you use.

### Reprocessing stored documents

```bash
python -m pyxon_parser.reprocess --list
python -m pyxon_parser.reprocess --document "<name or id>" --mode auto [--ocr nuqta] [--source pdfs/]
```

Reprocessing is versioned (skipped when the stored `pipeline_version` is current unless
`--force`), replaces the document's SQL rows and Qdrant points, and verifies that SQL chunk ids
equal Qdrant point ids, that every content page is covered and that provenance validates. Other
documents are never touched. With embedded Qdrant (`data/qdrant`), stop the Streamlit app first:
the local store is locked by one process.

## Benchmark

Full report: [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md). Raw outputs:
`benchmarks/results/2026-12-01_r3_*` (dataset, corpus and configuration hashes in the `_manifest`).

79 annotated questions in 8 datasets: 4 vocalized Arabic books (development) and 6 held-out
fixtures (Arabic educational, scientific, technical, fully vocalized; English policy; mixed AR/EN).
The benchmark ingests all 12 documents into an isolated temporary store (`--mode isolated`);
preflight: 79/79 valid.

| Retrieval (hybrid + rerank) | n | Hit@1 | Hit@5 | MRR | nDCG@10 | Mean latency |
|---|---:|---:|---:|---:|---:|---:|
| Production chunks (1,400 chars), auto → dynamic | 15 | 0.467 | 1.000 | 0.658 | 0.715 | 58 ms |
| Production chunks, forced fixed | 15 | 0.267 | 1.000 | 0.554 | 0.660 | 75 ms |
| 400-char chunks, all 12 documents, auto | 58 | 0.724 | 0.879 | 0.801 | 0.816 | 59 ms |

At the production size the held-out fixtures are single chunks, so only the 15 book questions are
rank-evaluable. The 400-char run is a measurement configuration that makes every document
multi-chunk. Breakdowns by genre, language, question type, vocalization and split, plus answer
quality (local extractive and generative), are in the report.

```bash
python -m pyxon_parser.rag_benchmark --mode isolated --chunking fixed,dynamic,auto --no-answers --local     --output benchmarks/results/<run-id>.json
python scripts/chunking_quality.py <out.json> <files...>
python scripts/perf_repeats.py <out.json> --repeats 5 --workload small=<file> --workload large=<file>
```

The older two-document smoke benchmark (`python -m pyxon_parser.benchmark --seed-samples`) still
runs in the UI's evaluation tab. It checks execution paths, not quality.

### Performance, memory and scalability

```bash
python -m pyxon_parser.scale_benchmark --output benchmarks/scale_results.json --targets 500,1000,2000
```

Isolated temporary stores, LLM disabled. Measured on a 12-thread CPU laptop (Windows, CPU inference):

| Step | Vectors | Ingest throughput | Peak RSS | Dense p95 | Sparse p95 | Hybrid+rerank p95 |
|---|---:|---:|---:|---:|---:|---:|
| Model loaded (cold start 25 s) | 0 | – | 1209 MB | – | – | – |
| All 16 samples + corpus files | 19 | 6.7 chunks/s | 1259 MB | 49.5 ms | 28.5 ms | 40.2 ms |
| Synthetic growth | 501 | 21.5 chunks/s | 1350 MB | 31.2 ms | 34.5 ms | 50.5 ms |
| Synthetic growth | 981 | 20.6 chunks/s | 1354 MB | 34.0 ms | 32.9 ms | 50.3 ms |
| Synthetic growth | 1968 | 20.3 chunks/s | 1362 MB | 89.8 ms | 46.1 ms | 74.1 ms |

Chunk coherence at 1968 chunks: boundary score 0.996, fragment ratio 0.003. Reopening the store
at that size takes 0.21 s. Synthetic documents are sampled corpus sentences: they measure scale,
not answer quality. `benchmark.py` now reports process RSS (`process_rss_peak_mb`, model included);
the earlier 0.2 MB figure was Python-heap only.

### Ingestion and model-request performance

Measured on a 66-page Arabic book (87 chunks) with the configured model
([report](docs/PERFORMANCE_OPTIMIZATION_REPORT.md)):

| | Before | After |
|---|---:|---:|
| First ingestion (incl. document analysis) | 49.3 s | 34.6 s |
| Re-opening the same file | 47–66 s, 7 model requests | 3.9–4.0 s, 0 requests, vectors reused |

- **Parallel section analysis:** sections are analysed in parallel. The default is 6 workers
  (`SEMANTIC_PARALLEL_REQUESTS`, capped at 8). Transient errors are retried with jittered
  exponential backoff (`SEMANTIC_BACKOFF_SECONDS`) and `Retry-After` is honoured. Permanent
  errors are not retried.
- **Persistent cache:** the analysis cache survives re-ingestion and restarts. It is keyed by
  content, pipeline, model, prompt, configuration, output language and the stored chunk set.
- **Staged ingestion:** the UI indexes first (the document is searchable at once) and runs the
  optional semantic analysis as a separate stage.

## Arabic Language and Harakat Support

Full report and numbers: [docs/ARABIC_HARAKAT_COMPLIANCE.md](docs/ARABIC_HARAKAT_COMPLIANCE.md).

- **Text representations:**
  - every mark is kept in stored, chunked, embedded, displayed, cited and copied text, in logical
    Unicode order (NFC, presentation forms mapped back, no visual reshaping);
  - a separate mark-free copy is used only for the sparse index and query matching;
  - the display modes «تشكيل المصدر / تشكيل جزئي / بلا تشكيل» only change what is shown.
- **Extraction fidelity** on a vocalized test document (343 marks):
  - TXT, DOCX and DOC: exact (CER 0, DER 0);
  - Word-generated PDF: DER 0.002, mark F1 0.997 after a fix for heading marks that Word places
    on raised baselines;
  - book pages (held-out, 7 pages): CER 0.0073, DER 0.0116, reproduced with the current code.
    These references are AI-transcribed and not human-verified.
- **Round trip:** fixed and dynamic chunks survive SQL → Qdrant → restart byte for byte. SQL and
  Qdrant ids stay equal. No chunk starts with a mark or separates a letter from its marks, and
  UI truncation is grapheme-safe.
- **Diacritic-insensitive search:** fully vocalized, shadda-only and unvocalized forms of the same
  query give identical results with sparse and with hybrid+rerank retrieval (Recall@1 = 1.00 for
  all three forms on the test document).
- **No invented vocalization:** source quotes are never vocalized by a model. The answer prompt
  forbids adding harakat that are not in the source.
- **Typography:** RTL with Noto Naskh Arabic, then Amiri, then IBM Plex Sans Arabic, and
  `line-height: 2.05` so stacked marks are not clipped.

```bash
python -m pyxon_parser.harakat_benchmark   # extraction, round trip and query-variant benchmark
pytest tests/test_harakat_regression.py
```

## Tests and quality

```bash
ruff check .
pytest --cov=pyxon_parser --cov-report=term-missing
```

Tests cover:
- Arabic normalization without source mutation, and language detection;
- strategy routing and structural preservation;
- TXT/DOCX parsing and invalid input;
- metrics, causal routing and context, and processing timings;
- the security fixes.

GitHub Actions runs lint and tests on every push and pull request.

**Last local run (2026-12-01):**
- 265 passed, 3 skipped. One skipped test needs `PYXON_ARABIC_BOOKS`; two are live-provider tests
  that need `RUN_LIVE_TESTS=1`.
- `ruff check` and `ruff format --check` are clean.

## Decisions and trade-offs

| Decision | Benefit | Trade-off |
|---|---|---|
| Local multilingual embeddings | Private; no per-query cost | Larger image and cold start |
| Qdrant + SQLite FTS5 | Clear vector/SQL separation; portable demo | SQLite is single-node |
| Deterministic router | Explainable and benchmarkable | Subtle topic shifts may need semantic classification |
| RRF hybrid fusion | Robust dense + exact matching | Adds a retrieval path |
| Preserve source + normalize copy | Exact Arabic and higher recall | Stores two text forms |

## Security and limitations

- Upload extensions are allow-listed and each file is limited to 25 MB in the UI.
- DOC conversion uses a fixed executable, argument list, timeout, and temporary file; no shell is invoked.
- Document text is untrusted data and is never executed or inserted into a system prompt here.
- Pages without a usable text layer are reported explicitly (`unresolved`) and are not silently
  indexed. OCR models are optional extras; configure `OCR_PROVIDER=nuqta` (CPU works but takes
  minutes per page) for scanned-only PDFs.
- Embedded storage targets a demo/single instance. Production needs auth, tenant filters, PostgreSQL, backups, and asynchronous ingestion.
- Graph RAG and RAPTOR are future experiments, not default complexity without benchmark evidence.
- Known limitations measured in this round:
  - Word-generated PDFs: neutral punctuation and table cells follow the drawn glyph order.
  - Mixed Arabic/English PDF lines can be reordered.
  - Ranking metrics at the production chunk size rest on 15 development questions.
  - Causal answers can still mix in events from a later episode.
  - Details: [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md) and
    [docs/SECURITY_REVIEW.md](docs/SECURITY_REVIEW.md).

## Analysis modes and safe reprocessing

- **Local mode** performs parsing, normalization, keyword extraction, hybrid retrieval, grounded
  extractive answers, verified metadata answers, and document-wide extractive summarization.
  Keywords (repeated body phrases) and named entities (dialogue speaker labels and quoted
  names seen at least twice) are separate lists; neither is presented as a semantic concept.
- **Semantic mode** is enabled only when `SEMANTIC_MODEL` is configured. It returns validated,
  source-grounded concepts, central-idea synthesis, and multi-passage answers; it rejects named
  entities used as themes.

The query-intent router distinguishes factual/entity questions, summaries, metadata, concepts,
central ideas, relationships, comparisons, and multi-hop questions. In local mode, relationship
questions return the retrieved evidence with `EVIDENCE_FOUND_SYNTHESIS_REQUIRED` instead of
pretending the evidence is absent.

After reprocessing, the Streamlit analysis page exposes **معاينة النص المستخرج** and
**معاينة المقاطع النصية**. The page inspector uses the stored source PDF and the actual raw,
display, and retrieval representations; the chunk inspector uses stored SQL chunks and the active
embedding tokenizer. Source files are therefore stored in the local SQLite database for inspection;
deployments handling sensitive documents should encrypt storage and apply retention policies.

The pipeline version is stored with every document. Uploading the same source file again, or
running `python -m pyxon_parser.reprocess`, is a safe, idempotent document-level reprocess: its SQL
chunks and FTS rows are replaced, old Qdrant points for that document are deleted, new vectors are
inserted and the result is verified. Unrelated documents are untouched.

## Project layout

```text
src/pyxon_parser/
├── parsers.py       # PDF, DOC, DOCX, TXT; page provenance spans
├── pdf_layout.py    # glyph-level Arabic PDF reconstruction
├── extraction.py    # quality gate, OCR adapters, native/ocr/auto/compare modes
├── structure.py     # layout-based block classification
├── provenance.py    # chunk span / coverage / geometry validation
├── reprocess.py     # versioned, verified reprocessing CLI
├── ocr_eval.py      # CER/WER/DER/boundary metrics
├── arabic.py        # harakat-safe normalization
├── analysis.py      # deterministic structure and concept analysis
├── semantic.py      # model-agnostic deep thematic analysis + local fallback
├── chunking.py      # fixed/dynamic strategies
├── embeddings.py    # multilingual embeddings
├── storage.py       # SQLite/FTS5 + Qdrant
├── retrieval.py     # hybrid RRF
├── pipeline.py      # ingestion API
└── benchmark.py     # evaluation suite
```

## Assumptions and reviewer questions

- “Vector DB and SQL DB” means two explicit storage concerns; embedded Qdrant and SQLite satisfy the demo and preserve production migration paths.
- Diacritics must remain exact in source/display text, while retrieval should match with or without them.
- The online demo is an evaluation environment, not a multi-tenant production service.
- Should scanned-PDF OCR be considered part of PDF support, or only machine-readable PDFs?
- Must legacy binary DOC run in the hosted demo, or is documented Docker support sufficient?

## RAG integration example

```python
from pyxon_parser import DocumentPipeline

pipeline = DocumentPipeline()
pipeline.ingest("arabic.txt", open("samples/arabic_harakat.txt", "rb").read())
context = pipeline.search("أين تقع الرياض؟", limit=5)

# Feed result.text to an LLM; use document_id and metadata for citations.
```
