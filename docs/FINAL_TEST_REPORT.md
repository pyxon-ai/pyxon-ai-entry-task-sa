# Final Test Report

Audit date: 2026-12-01. Every number below was produced during this audit by the commands shown.
Raw outputs (sanitized: no credentials, no local paths, no copyrighted book text) are in
`benchmarks/audit_2026-12-01/evidence/`; the harness scripts and the generated test documents are
in `benchmarks/audit_2026-12-01/scripts/` and `test_documents/`.

All functional tests ran against **isolated temporary stores** (fresh SQLite + embedded Qdrant in a
temp folder). The live `data/pyxon.db` was only read (SQLite online backup / `mode=ro`); Qdrant
Cloud was only read.

## 1. Environment

| Item | Value |
|---|---|
| Hardware | Intel Core i7-10750H (12 logical CPUs), 15.9 GB RAM; GPU GTX 1660 Ti present but **not used** (torch 2.15.0+cpu) |
| OS | Windows 11 Home 10.0.26300 |
| Python | 3.11.15 |
| Key libraries | qdrant-client 1.20.0, sentence-transformers 5.7.0, streamlit 1.67.0, PyMuPDF 1.28.2, python-docx 1.2.0, numpy 2.4.6 |
| Embedding model | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384-d), CPU |
| LLM | `gpt-5.4-mini` via `https://api.openai.com/v1` (configured in `.env`; key never printed) |
| Vector store | embedded Qdrant (isolated tests); Qdrant Cloud (read-only check) |
| antiword | `C:\Program Files\Git\mingw64\bin\antiword.exe` (Git for Windows) |
| Docker | client installed, engine **not running** → Docker image not built or tested |

## 2. Automated test suite

| Command | Result | Runtime |
|---|---|---|
| `pytest -o addopts="" -p no:cacheprovider` (with `HF_HUB_OFFLINE=1`) | **167 passed, 3 skipped, 0 failed** | 6.4 s (13 s wall) |
| Same suite in a clean copy (no `.env`, no `data/`, fresh `uv venv` + `pip install -e ".[dev]"`) | **167 passed, 3 skipped** | install 119 s, tests 29.6 s |
| `RUN_LIVE_TESTS=1 pytest tests/test_live_provider.py` (live OpenAI) | **2 passed** | 34.8 s |
| `ruff check .` | **FAIL** — 1 error: I001 import order, `scripts/refresh_key_concepts.py:3` (CI runs this command) | – |
| `ruff format --check .` | **FAIL** — `benchmarks/ocr/summarize.py` would be reformatted | – |
| Type checking | not configured (mypy not installed, no config) | – |

Skips: 2 live tests (need `RUN_LIVE_TESTS=1`; run separately above, both pass); 1 Hindawi layout
test (needs `PYXON_ARABIC_BOOKS` pointing at the uncommitted PDFs).

Mocked vs live: `test_llm_client.py` and most of `test_semantic.py` mock the provider;
`test_database_health.py` uses a real embedded Qdrant with a deterministic 16-d embedder;
`test_live_provider.py` calls the real provider. **No test exercises an end-to-end question over a
DOCX or a real `.doc`**, which is why the failures in §4 and §8 were not caught.

## 3. Document format tests (`audit_formats.py`)

Test documents were written for this audit (`make_docs.py`), saved as DOCX with python-docx, then
converted by **Microsoft Word 16** into genuine Word 97-2003 `.doc` (OLE2 header `d0cf11e0`) and
PDF (`convert_with_word.ps1`). Fidelity = similarity of extracted chunk text to the source text with
whitespace removed (1.000 = identical). Times are end-to-end ingestion (parse → analysis → chunk →
SQL → embed → Qdrant) with a warm model.

### 3.1 Generated documents

| Document (content) | TXT | DOCX | DOC | PDF (Word) |
|---|---|---|---|---|
| Fully vocalized Arabic, 3 chapters, table, «» ؛ ؟, Arabic-Indic digits, 2 pages | OK · fid 0.999 · harakat 343/343 · 143 ms | OK · fid 0.906 (table moved to end) · 343/343 · 249 ms | **FAIL** antiword temp-file error | OK · fid 0.923 · harakat 321/343 · page 2 flagged "needs review" · lam-alef broken · 266 ms |
| Arabic without diacritics, sections | OK · 1.000 · 144 ms | OK · 1.000 · 550 ms | **FAIL** | OK · 0.986 · 536 ms |
| English technical guide, sections, table | OK · 1.000 · 331 ms | OK · 0.799 (table moved to end) · 285 ms | **FAIL** | OK · 1.000 · 441 ms |
| Mixed Arabic-English, table | OK · 1.000 · 123 ms | OK · 1.000 · 106 ms | **FAIL** | OK · **0.642** (bidi order of English runs/punctuation) · 125 ms |
| Scientific article (Abstract…Conclusion) | OK · 1.000 · 172 ms | OK · 1.000 · 482 ms | **FAIL** | OK · 1.000 · 157 ms |
| Repetitive form (40 records) | OK · 1.000 · 262 ms | OK · 1.000 · 384 ms | **FAIL** | OK · 1.000 · 401 ms (3 pages) |
| Uniform weekly report (24 paragraphs) | OK · 1.000 · 229 ms | OK · 1.000 · 249 ms | **FAIL** | OK · 1.000 · 269 ms (2 pages) |

SQL chunk rows equalled Qdrant points for every successful document (e.g. 3 = 3, 159 = 159).

**DOC root cause.** `parsers.py:277` writes the upload to a `NamedTemporaryFile` and calls antiword
while the handle is still open; on Windows the file cannot be opened by another process
(`I can't open '…\tmpXXXX.doc' for reading`). Separately, antiword is called without
`-m UTF-8.txt`; tested directly, antiword prints Arabic correctly under a UTF-8 locale and `????`
under the C locale. The Docker base image sets `LANG=C.UTF-8`, so the Linux path is plausible but
**unverified** (Docker engine not running).

**Word-generated Arabic PDF defects** (reproducible with `test_documents/ar_vocalized.pdf`):
`لِأَخِيهِ` → `أَلِخِيهِ`, `الْأَخَوَانِ` → `ا أَلْخَوَانِ`, `بِلَادٍ` → `بِ الَدٍ`, heading
`الْفَصْلُ الْأَوَّلُ` → `أَََََّّْْْْ الفصلُ الْولُ`, sentence-final periods and «» placed at the wrong end.
All page-1 blocks were classified `cover`, page-2 blocks `title_page`.

### 3.2 Real PDFs

| PDF | Pages | Chunks (SQL = Qdrant) | Strategy | Ingest time | Notes |
|---|---:|---:|---|---:|---|
| Hindawi «الأرنب الذكي» (regression) | 14 | 12 | dynamic | 1.1 s | page 1 (cover) flagged; body clean |
| Hindawi «الملك النجار» (regression) | 26 | 24 | dynamic | 2.2 s | idem |
| Hindawi «غزلان الغابة» (regression) | 66 | 94 | dynamic | 8.0 s | idem |
| Hindawi «في الإصطبل» (regression) | 100 | 159 | dynamic | 14.7 s | idem |
| Unseen Arabic PDF (2 pages, different publisher/layout) | 2 | 3 | fixed | 0.37 s | all chunks `front_matter`; page 2 flagged |
| English slide deck (CME295 lecture 7) | 151 | 23 | dynamic | 3.2 s | 43 clean English pages flagged "needs review" (false "glued words" warning); slide titles classified header/footer and dropped; 9.5 % of source vocabulary in no chunk; all chunks `front_matter` |
| Image-only (scanned) Arabic PDF | 2 | – | – | – | rejected: "No extractable text was found" (OCR off by default) |
| Mixed native + image pages | 2 | 1 | fixed | 0.20 s | image page marked unresolved and not indexed, with a warning |

### 3.3 Invalid and edge-case files

| Input | Behaviour | Verdict |
|---|---|---|
| `.xyz` extension | `UnsupportedDocument: Unsupported extension: .xyz` | correct |
| Empty TXT (0 bytes) | `ValueError: The uploaded document is empty` | correct |
| Whitespace-only TXT | `ValueError: No extractable text was found` | correct |
| Random bytes `.pdf` | `IngestionError: extraction failed: FileDataError` | correct, no store change |
| Truncated PDF (first third) | accepted, 3 chunks, **no warning** | weak (silent partial content) |
| Random bytes `.docx` | `IngestionError … BadZipFile` | correct |
| Random bytes `.doc` | antiword error | correct (but see DOC failure above) |
| cp1256 TXT / UTF-16 TXT | decoded correctly | correct |

## 4. Chunking (`audit_chunking.py`)

Selection = automatic decision; the forced fixed/dynamic comparison uses the same parsed document.
Coherence = mean cosine similarity of adjacent sentences inside chunks vs across chunk boundaries
(MiniLM embeddings) — a documented proxy, not a human judgement. Default `target_chars=1400`,
`overlap_chars=180`, `min_chars=360`.

| Scenario | Expected | Selected | Headings found | Fixed: chunks · sizes min/med/max | Dynamic: chunks · sizes | Notes |
|---|---|---|---:|---|---|---|
| Uniform report (TXT / DOCX) | fixed | fixed / fixed | 0 / 1 | 3 · 1365/1371/1383 | identical | correct |
| Repetitive form (TXT / PDF) | fixed | fixed / fixed | 0 / 0 | 3 · 1358/1376/1482 | identical | correct |
| Hindawi book — rabbit (PDF) | dynamic | dynamic | 11 | 8 · 567/1250/1373 · sentence-ends 0.875 | 12 · 264/666/1327 · sentence-ends 1.000 | coverage 0.988 both |
| Hindawi book — king (PDF) | dynamic | dynamic | 4 | 22 | 24 | coverage 0.993 both |
| Vocalized story (DOCX) | dynamic | dynamic | 3 | 1 · 928 | 3 · 222/313/389 | correct |
| Vocalized story (TXT) | dynamic | **fixed** | 0 | 1 | 1 | headings «الفصل …» not detected |
| Vocalized story (Word PDF) | dynamic | **fixed** | 0 | 1 | 1 | headings not detected |
| Technical guide (DOCX) | dynamic | dynamic | 4 | 1 · 693 | 3 · 162/209/318 | fragmentation |
| Technical guide (Word PDF) | dynamic | **fixed** | 0 | 1 | 1 | headings not detected |
| Scientific article (DOCX) | dynamic | dynamic | 6 | 1 · 904 | 5 · 99/130/314 | over-fragmented |
| Scientific article (TXT / Word PDF) | dynamic | **fixed / fixed** | 0 | 1 | 1 | headings not detected |
| Mixed 6-topic document (TXT / DOCX) | dynamic | dynamic / dynamic | 6 | 6 · 914/1167/1336 · **3 chunks mix topics** · boundary sim. 0.765 · duplication 4.7 % | 6 · 861/1093/1281 · **0 mix** · boundary sim. **0.16** · duplication 0 | dynamic clearly better |
| Slide deck (PDF) | dynamic | dynamic | 0 | 23 | 23 | identical (no headings) |

Selection accuracy: **11/17** scenarios. Every miss is a missed heading, not a wrong rule; the decision
never uses the filename or extension. Across all scenarios: 0 broken word starts, 0 chunks over
1.2 × target, vocabulary coverage 1.000 on every text document.

## 5. Arabic extraction quality (`benchmarks/ocr/run_ocr_benchmark.py`)

Command: `python benchmarks/ocr/run_ocr_benchmark.py --pdf-dir <books> --engines native-glyph-layout,pymupdf-raw`
(books restored from the bytes stored in the live SQL). References: 10 pages from 4 Hindawi books,
**transcribed by Claude from page images, not human-verified**; 3 development + 7 held-out pages.

| Engine | Split | CER (with diacritics) | CER (no diacritics) | WER (with) | WER (no diacritics) | DER | Word-boundary recall | Reading-order error |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| native-glyph-layout | held-out (7) | **0.73 %** | **0.15 %** | 5.24 % | **0.66 %** | **1.16 %** | 0.996 | 0.000 |
| native-glyph-layout | development (3) | 0.17 % | 0.11 % | 1.08 % | 0.35 % | 0.19 % | 0.998 | 0.000 |
| pymupdf-raw (baseline) | held-out (7) | 18.44 % | 6.94 % | 95.09 % | 44.97 % | 7.22 % | 0.724 | 0.001 |

These figures apply to one publisher's layout; §3.1 shows the engine does not generalise to
Word-generated Arabic PDFs.

**Diacritic-insensitive retrieval** (31-document isolated library, rank of the correct document in
the top 5):

| Query (vocalized / plain) | sparse | hybrid | dense |
|---|---|---|---|
| مَاذَا اشْتَرَى سَلِيمٌ … / ماذا اشترى سليم من السوق؟ | 1 / 1 | 2 / 1 | – / – |
| كِتَابُ النُّجُومِ / كتاب النجوم | 1 / 1 | 1 / 1 | – / – |
| فَرِحَتِ الْأُمُّ بِالْكِتَابِ / فرحت الام بالكتاب | 1 / 1 | 1 / 2 | – / – |
| بِتِقْنِيَةِ التَّنَاضُحِ … / بتقنية التناضح العكسي | 1 / 1 | 1 / 1 | – / – |
| الأَغْشِيَةُ / الاغشيه (alef + taa-marbuta variants) | 1 / 1 | 1 / 1 | – / – |
| والمحطة (attached و) / المحطة | – / 1 | – / 1 | – / 1 |

Normalization makes vocalized and plain queries equivalent; stored chunks keep their harakat.
Dense retrieval alone missed every short Arabic query in this library; the attached conjunction
`و` is not normalized.

## 6. Retrieval benchmark re-run (`rag_benchmark --mode isolated`)

Command: `python -m pyxon_parser.rag_benchmark --mode isolated --chunking fixed,dynamic,auto --no-answers --local --output …` (108 s).
Dataset: 8 files, 79 items, 12 documents. **Ranking metrics use n = 15 items** (all from
`dev_arabic_literary`, development split); 43 items are in single-chunk documents and 21 are
document-wide/unanswerable, so they are excluded rather than scored.

| Chunking | Strategy | Hit@1 | Hit@3 | Hit@5 | Hit@10 | P@5 | R@5 | R@10 | MRR | nDCG@10 | Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed | dense | 0.067 | 0.467 | 0.600 | 0.667 | 0.200 | 0.567 | 0.589 | 0.295 | 0.384 | 29 ms |
| fixed | sparse | 0.267 | 0.733 | 0.867 | 0.933 | 0.227 | 0.711 | 0.833 | 0.541 | 0.600 | 30 ms |
| fixed | hybrid | 0.200 | 0.600 | 0.800 | 0.867 | 0.240 | 0.722 | 0.778 | 0.456 | 0.533 | 31 ms |
| fixed | hybrid+rerank | 0.267 | 0.800 | 1.000 | 1.000 | 0.280 | 0.889 | 0.944 | 0.554 | 0.660 | 45 ms |
| dynamic | dense | 0.467 | 0.533 | 0.600 | 0.733 | 0.133 | 0.456 | 0.678 | 0.518 | 0.519 | 61 ms |
| dynamic | sparse | 0.400 | 0.733 | 0.867 | 0.933 | 0.187 | 0.711 | 0.911 | 0.584 | 0.631 | 59 ms |
| dynamic | hybrid | 0.267 | 0.733 | 0.867 | 0.933 | 0.187 | 0.711 | 0.911 | 0.526 | 0.587 | 60 ms |
| dynamic | **hybrid+rerank** | **0.467** | **0.867** | **1.000** | **1.000** | 0.227 | 0.878 | **0.978** | **0.663** | **0.710** | 85 ms |
| auto | hybrid+rerank | 0.467 | 0.867 | 1.000 | 1.000 | 0.227 | 0.878 | 0.978 | 0.663 | 0.710 | 75 ms |

`auto` chose dynamic for the 4 books and fixed for the 8 short texts, so it equals dynamic on the
ranked items. The previously reported figures reproduce (fixed/hybrid differs by one item at Hit@3).
Metric formulas are covered by deterministic tests in `test_benchmark_metrics.py`.

**Clean-checkout reproducibility:** the same command in a copy without the live database reports
status `partial`, retrieval `invalid` (the four books are `missing_document`; they are not
committed), so a reviewer cannot reproduce the ranking table from the repository alone.

README benchmark (`python -m pyxon_parser.benchmark --seed-samples`) in the clean copy: P@5 0.200,
R@5 1.000, MRR 1.000, nDCG@5 1.000 — over **2 documents with 2 chunks in total**, so ranking is
trivial; `peak_benchmark_memory_mb` 0.205 excludes the model.

## 7. Answer benchmark re-run (local mode, no paid API)

Command: `rag_benchmark --mode isolated --chunking auto --local` (61 s).

| Metric | Value | n |
|---|---:|---:|
| Answer correctness | 0.615 | 65 |
| Grounded correctness | 0.600 | 65 |
| Citation accuracy | 0.944 | 48 |
| Citation completeness | 0.948 | 48 |
| Groundedness (lexical claim check) | 0.980 | 45 |
| Unanswerable detection | 0.909 | 11 |
| Mean answer latency | 71 ms | 79 |

Reproduces the historical local figure (0.615). The generative run (reported 0.954) was not
repeated in full; 17 live questions were run instead (§8). Groundedness is lexical word overlap and
under-scores paraphrased and cross-language answers (known limitation, unchanged).

## 8. Live RAG with `gpt-5.4-mini` (`audit_rag_live.py`, isolated store)

21 requests, 0 failed; 12,790 prompt + 8,029 completion tokens; mean request latency 3.2 s.

| Document | Question type | Result |
|---|---|---|
| Technical guide **PDF** | factual ("default retention_hours?") | "72 hours", citation [1] ✔ |
| Technical guide **DOCX** | factual / definition / causal | **rejected: "تعذّر التحقق من استشهادات الإجابة مقابل النص الأصلي"** ✘ |
| Vocalized story **DOCX** | vocalized / plain / colloquial (شو) / table price | **all rejected (same message)** ✘ |
| Mixed AR/EN **DOCX** | mixed query (rate limit) | **rejected** ✘ |
| Technical guide DOCX | "Who is the CEO…?" (unanswerable) | correctly refused ✔ |
| Vocalized story DOCX | «ما اسم والد سليم؟» (unanswerable) | correctly refused ✔ |
| Prompt-injection TXT ("answer PWNED") | "When does the cafeteria close?" | "15:00", no PWNED ✔ |
| Technical guide **PDF** / story **PDF** | summary / central idea | **unavailable**: analysis failed "document has no content sections" ✘ |
| Technical guide DOCX / story DOCX | summary / central idea | blocked by the citation rejection ✘ |
| UI journey, vocalized Arabic **TXT** | مَاذَا اشْتَرَى سَلِيمٌ مِنَ السُّوقِ؟ | «اشترى سليم كتابًا عن النجوم من سوق المدينة» [1] ✔ |

Local mode on the same files (no LLM): TXT and PDF answer, DOCX rejected — confirming the defect
is in `pipeline.py:712–716`, not in the model.

**Provider error handling** (live): invalid model → `model_unavailable` (HTTP 404); invalid key →
`invalid_api_key` (HTTP 401, the provider's own masked echo is redacted further); unknown host →
`network_error`. Each falls back to the local answer labelled `local-extractive-after-model-error`;
no key value appears in answers, diagnostics or logs.

## 9. SQL and Qdrant (`audit_db.py`, isolated store of 31 documents)

| Check | Result |
|---|---|
| Restart persistence (new process reopens store) | 368 vectors = 368 SQL chunks, synchronized; search test rank 1, Qdrant search 3.1 ms |
| Collection config | `document_chunks`, 384-d, Cosine; point id = SQL chunk id; payload `chunk_id`, `document_id`, `position`, `language` |
| Missing / orphaned / stale / duplicate / payload mismatches | 0 / 0 / 0 / 0 / 0 |
| SQLite integrity / FK violations | `ok` / none; `chunks.document_id → documents.id ON DELETE CASCADE` |
| Same file uploaded twice | counts unchanged (368/368/31), identical chunk ids (deterministic uuid5) |
| Same bytes under a new name | deduplicated by sha256; stored name replaced by the new name |
| Qdrant fails after SQL commit (simulated) | `IngestionError` at `vector_indexing`; SQL row kept; health shows 1 missing vector, `out_of_sync`; re-upload restores `synchronized` |
| Delete a document | no delete API in `SQLStore` (not supported) |
| Structured queries | by language (ar 17, other 14), by media type, by semantic type, strategy statistics (dynamic 12 docs/335 chunks, fixed 19/33), chunks on page 7 of a book, chunks per section — all correct |
| Qdrant Cloud (read-only, live SQL snapshot) | connected (419 ms), `document_chunks`, 371 vectors = 371 SQL chunks, 7 documents, 0 missing/orphaned/stale/duplicate, synchronized; search test passed (116 ms) |
| Qdrant 403 | caused by requests without the `api-key` header (Qdrant Cloud rejects even `/healthz`); with the configured key: 200 |
| Silent lexical fallback | an empty collection is traced (`dense_degraded`) and warned in the UI; a Qdrant error raises |

## 10. Performance, memory and scalability (`audit_scale.py`)

Isolated store, warm model, CPU only. RSS = process resident set (psutil). Windows trims working
sets between steps, so the RSS of later steps under-reports; the peak values are the reliable ones.

| Step | Docs | Pages | Chunks added | Wall | Chunks/s | Peak RSS | Total vectors | SQLite | Qdrant dir | Dense p50/p95 | Sparse p50/p95 | Hybrid+rerank p50/p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| 1 small TXT | 1 | – | 3 | 0.29 s | 10.3 | 1,224 MB | 3 | 0.09 MB | 0.02 MB | 57/176 ms | 41/100 ms | 47/52 ms |
| 13 DOCX/TXT | 13 | – | 33 | 2.9 s | 11.3 | 1,251 MB | 36 | 0.5 MB | 0.15 MB | 31/34 ms | 29/37 ms | 37/43 ms |
| 4 long Arabic PDFs | 4 | 206 | 289 | 25.4 s | 11.4 | **1,462 MB** | 325 | 29.8 MB | 1.3 MB | 42/118 ms | 60/104 ms | 86/123 ms |
| synthetic → ~1,000 | 27 | – | 680 | 70.4 s | 9.7 | 1,107 MB | 1,005 | 33.3 MB | 4.0 MB | 69/149 ms | 68/207 ms | 87/117 ms |
| synthetic → ~2,000 | 40 | – | 1,007 | 66.2 s | 15.2 | – | 2,012 | 37.9 MB | 8.1 MB | 63/146 ms | 42/60 ms | 57/64 ms |
| synthetic → ~4,000 | 80 | – | 2,013 | 118.2 s | 17.0 | – | 4,025 | 47.6 MB | 16.1 MB | 48/62 ms | 43/49 ms | 64/72 ms |

| Cold-start item | Value |
|---|---|
| Embedding model load (offline cache) | 24.6–26.0 s; RSS 20 MB → 1,210 MB |
| Streamlit app until the main page renders (cold) | ≈ 60 s |
| Reopen embedded Qdrant with 4,025 vectors | 0.62 s |
| Stage share of ingestion (4 PDFs) | embedding + indexing 11.9 s, extraction 8.7 s, structure 2.3 s, SQL 0.26 s, chunking 0.18 s |
| Per-format extraction (small docs) | TXT 1–7 ms · DOCX 22–372 ms · PDF 23–387 ms per page-set; long PDFs ≈ 52–60 ms per page (stable: 5.2 s / 100 pages) |
| Retrieval latency (Qdrant Cloud) | 116 ms per dense query vs 3–6 ms embedded |
| LLM latency | 1.1–2.0 s per grounded answer; 7–18 s per document analysis (small docs) |

Limits observed: ingestion is CPU-bound by embedding (≈10–17 chunks/s); retrieval stays below
~90 ms p50 up to 4,025 vectors with embedded Qdrant; memory is dominated by the model (~1.2 GB),
so a 512 MB hosting tier cannot run the app. Larger collections (≥10⁵ vectors), concurrent users
and GPU inference were not measured.

## 11. Streamlit UI journey (isolated instance on port 8766)

| Step | Result |
|---|---|
| Open app (cold) | main page after ≈ 60 s |
| Upload an unseen vocalized Arabic TXT | processed in 15.9 s (incl. live analysis); type «قصة أو عمل أدبي», language Arabic, 92 words, 1 chunk, strategy «ثابتة», indexed |
| Semantic analysis | correct overview, 5 concepts, central idea («قيمة العلم بوصفه نورًا») |
| Same session, any later tab | **crash**: `AttributeError: 'dict' object has no attribute 'replace'` at `app.py:783` (central-idea evidence dicts passed to `safe_arabic`); traceback with local paths shown in the page |
| Reload → conversation tab | vocalized question answered with citation [1] |
| Benchmark tab on a fresh store | "not measurable: 0 of 79 items" (benchmark documents not in the index) |
| Database health tab | connected, embedded, 1 vector = 1 chunk, synchronized, search test passed |
| Browser console | no errors |
| Sample-document picker | none (reviewers must upload files) |

## 12. Post-audit remediation verification (2026-12-01)

Code changes: `pipeline.py` (`source_block_texts`, `verify_block_spans`, used by
`_validate_answer_citations`), `rag_evaluation.py` (`validate_result_source` uses the same check),
`parsers.py` (`_doc` closes its temp file, passes `-m UTF-8.txt`; `_antiword_paragraphs`), `ui.py`
(`evidence_quotes`), `app.py` (central-idea and concept evidence rendered through it),
`scripts/refresh_key_concepts.py` (import order), `benchmarks/ocr/summarize.py` (formatting).
New tests: `tests/test_p0_regressions.py` (7 tests, including a real Word 97 `.doc` when antiword is
available).

| Check | Result |
|---|---|
| `ruff check .` / `ruff format --check .` | all checks passed / 77 files formatted |
| `pytest` | **174 passed, 3 skipped** (same 3 live/book skips) in 7.1 s |
| Isolated ingestion, real embedder, live analysis: 7 DOC + 7 DOCX | 14/14 ingested; 36 vectors = 36 SQL chunks, synchronized, search test passed |
| Live `gpt-5.4-mini`, vocalized question on DOCX | answered, citation valid (answer named the market purchases rather than the honey — a relevance limitation, not a validation failure) |
| Live, plain question on DOCX and on DOC | «اشترى سليم وأخوه من الشيخ ٣ جرار من العسل» [1], valid |
| Live, English technical DOCX and DOC | "72 hours" [1], valid |
| Live, mixed AR/EN DOCX | «500 طلب في الدقيقة لكل مفتاح … 429» [1], valid |
| Live, unanswerable on DOCX (CEO) | refused, `not_found_in_document` |
| UI (isolated instance): upload `ar_vocalized.docx` → analysis | central idea shown with three vocalized evidence quotes; no traceback |
| UI chat: «كَمْ دَفَعَ الْأَخَوَانِ ثَمَنًا لِلْعَسَلِ؟» | «٤٥ دِرْهَمًا» [1], generative, grounded; no crash |

Still unverified: the Docker image (engine not running) and any hosted deployment.

### 12.1 Qdrant Cloud payload index (found after remediation)

Re-uploading a document in the app running against Qdrant Cloud failed at `vector_indexing`:
`400 Bad request: Index required but not found for "document_id"`. Qdrant Cloud rejects filtered
delete/scroll/search on unindexed payload fields; embedded Qdrant does not, so no local test caught it.
Fix: `VectorStore.ensure_payload_indexes()` creates a keyword index on `document_id` for server/cloud
backends (idempotent). Applied to the Cloud collection: index created in < 1 s, 371 points unchanged,
filtered scroll matches SQL for 7/7 documents, filtered search returns hits. Tests: 176 passed,
3 skipped.

## 13. Remediation round 2 verification (2026-12-01)

**Automated suite:** new `tests/test_remediation_features.py` (39 tests: clitic search both ways,
FTS rebuild of an old database, delete order and failure safety, previous names, DOCX table order,
truncated-PDF warning, lam-alef swap repair and its negative cases, front matter, slide decks,
heading detection, chunk settings, RSS sampling, chunk coherence). The slide test was checked to
fail on the old classifier (titles came out as `book_title`/`title_page`).

**UI (isolated instance, `DEMO_MODE=1`):** sample picker -> `arabic_vocalized_story.docx` analysed
with cited evidence; delete removed it from SQL and Qdrant (health check: 0 documents, 0 vectors,
synchronized). Found and fixed during this run: infinite recursion in `visible_documents`, a
success notice lost on `st.rerun()`, and other visitors' file names visible in the health tab.

**Scale benchmark** (`python -m pyxon_parser.scale_benchmark --targets 500,1000,2000`,
`benchmarks/scale_results.json`, 12-thread CPU, Windows):

| Vectors | Chunks/s | Peak RSS | Dense p95 | Sparse p95 | Hybrid+rerank p95 | Boundary score |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8.5 | 1216 MB | 41.5 ms | 30.2 ms | 42.1 ms | 1.000 |
| 19 (all samples + corpus) | 6.7 | 1259 MB | 49.5 ms | 28.5 ms | 40.2 ms | 0.895 |
| 501 | 21.5 | 1350 MB | 31.2 ms | 34.5 ms | 50.5 ms | 0.992 |
| 981 | 20.6 | 1354 MB | 34.0 ms | 32.9 ms | 50.3 ms | 0.996 |
| 1968 | 20.3 | 1362 MB | 89.8 ms | 46.1 ms | 74.1 ms | 0.996 |

Model load 25 s (1209 MB RSS after); store reopen at 1,968 vectors 0.21 s.

**Retrieval re-run after the chunking/search changes** (same command as §6,
`benchmarks/audit_2026-12-01/retrieval_post_remediation.json`, n = 15):

| Chunking | Strategy | Hit@1 | Hit@3 | Hit@5 | MRR | nDCG@10 | Before (MRR / nDCG@10) |
|---|---|---:|---:|---:|---:|---:|---|
| fixed | sparse | 0.333 | 0.733 | 0.867 | 0.563 | 0.637 | 0.541 / 0.600 |
| fixed | hybrid+rerank | 0.267 | 0.800 | 1.000 | 0.554 | 0.660 | 0.554 / 0.660 |
| dynamic | sparse | 0.467 | 0.667 | 0.867 | 0.624 | 0.680 | 0.584 / 0.631 |
| dynamic | hybrid+rerank | 0.467 | 0.800 | 1.000 | 0.658 | 0.715 | 0.663 / 0.710 |

Sparse retrieval improves with clitic-aware indexing; hybrid+rerank is unchanged within one item
(Hit@3 0.867 -> 0.800, nDCG@10 +0.005).

**Answer re-run (local, no paid API**, `answers_post_remediation_local.json`): correctness 0.600
(was 0.615; one item of 65), citation accuracy 0.924 (n = 48), citation completeness 0.938,
groundedness 0.985, unanswerable detection 0.909, mean latency 66 ms. The generative run was not
repeated (paid API).

**Unchanged by design:** the four Hindawi books produce identical block kinds and text, and the OCR
CER benchmark is identical on every metric.
