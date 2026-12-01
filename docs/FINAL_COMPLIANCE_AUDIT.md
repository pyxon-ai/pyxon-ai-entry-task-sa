# Final Compliance Audit — Pyxon AI Junior Engineer Entry Task

Audit date: 2026-12-01 · Auditor role: independent technical reviewer · Branch audited:
`codex/pyxon-rag-solution` (working tree, uncommitted).

Companion documents: [REQUIREMENTS_TRACEABILITY.md](REQUIREMENTS_TRACEABILITY.md)
(requirement-by-requirement verdicts), [FINAL_TEST_REPORT.md](FINAL_TEST_REPORT.md) (all commands
and measurements), [SUBMISSION_READINESS_REPORT.md](SUBMISSION_READINESS_REPORT.md) (verdict,
blockers, effort), [PR_DESCRIPTION.md](PR_DESCRIPTION.md).

## 1. Scope, sources and method

- **Requirements source:** the upstream `README.md` of `pyxon-ai/pyxon-ai-entry-task-sa`, fetched
  independently from GitHub at commit `84f6fd571e4176f056b1dde01aad0c438bbac561` (2026-01-31). The
  local `README.md` was modified by the solution and was **not** used as the requirements source.
- **Upstream deadline:** "Monday, February 2, 2026, 13:00 Amman time". The audit date is
  2026-12-01; whether submissions are still accepted must be confirmed with Pyxon AI (P0, §12).
- **Method:** static review of `src/`, `app.py`, deployment files and docs; the existing test suite;
  new isolated functional tests over 28 generated documents (TXT/DOCX/genuine DOC/PDF) and 8 real
  PDFs; re-runs of the repository's retrieval, answer and OCR benchmarks; live calls to the
  configured OpenAI model; a read-only check of Qdrant Cloud; a scalability run up to 4,025 vectors;
  a browser journey through the Streamlit UI. Production code was **not** modified.
- **Status vocabulary:** PASS (verified working), PARTIAL (works with material gaps), FAIL
  (verified not working or missing), BLOCKED (cannot be verified/delivered without an external
  action), OPTIONAL. Severity: P0 blocks submission, P1 major, P2 minor, P3 nice to have.

## 2. Repository structure and architecture (as implemented)

| Area | Files |
|---|---|
| UI | `app.py` (Streamlit, 1,520 lines), `src/pyxon_parser/ui.py` |
| Parsing | `parsers.py` (TXT/DOCX/DOC/PDF dispatch), `extraction.py`, `pdf_layout.py` (native glyph-layout Arabic engine), `arabic.py` (normalization, diacritics, language detection), `structure.py` (block roles: heading, body, header/footer, front matter) |
| Chunking | `analysis.py` (strategy decision), `chunking.py` (`IntelligentChunker`, fixed and dynamic) |
| Storage | `storage.py` (`SQLStore` — SQLite + FTS5; `VectorStore` — Qdrant embedded or cloud), `health.py` (SQL↔Qdrant consistency), `embeddings.py` (multilingual MiniLM, 384-d) |
| Retrieval / RAG | `retrieval.py` (dense, sparse, RRF hybrid, lexical rerank), `pipeline.py` (ingest, search, answer, citation validation), `question_analysis.py`, `intents.py`, `questions.py`, `answer_validation.py` |
| LLM | `llm_client.py` (stdlib HTTP client, OpenAI-compatible, SSRF guard), `semantic.py`, `document_analysis.py`, `summarization.py` |
| Evaluation | `benchmark.py`, `rag_benchmark.py`, `rag_evaluation.py`, `ocr_eval.py`, `benchmarks/` (datasets, corpus, OCR references) |
| Ops | `Dockerfile`, `render.yaml`, `.github/workflows` (ruff + pytest), `.env.example`, `pyproject.toml` |
| Tests | `tests/` — 170 tests (167 run by default) |

### One-document trace (verified with `ar_vocalized.docx`)

1. Upload (≤ 25 MB, `app.py:574`) → `DocumentPipeline.ingest(name, bytes)`.
2. `parsers.parse()` dispatches by extension → `_docx` reads paragraphs, then tables (appended last).
3. `structure.py` assigns block roles; `analysis.py:343–357` scores headings/length variance/tables/
   block count → `dynamic` (3 headings).
4. `IntelligentChunker` (target 1,400, overlap 180, min 360) → 3 chunks; ids are
   `uuid5(sha256:position:text[:80])`, document id `uuid5(sha256)` → idempotent re-upload.
5. `SQLStore.save_document` writes `documents`, `document_pages`, `chunks`, FTS5 in one transaction.
6. `VectorStore.delete_document` then `upsert` (point id = chunk id, payload with document id,
   position, language). A failure here raises `IngestionError(stage="vector_indexing")`.
7. Optional LLM analysis (`document_analysis.py`) stores summary, concepts, central idea.
8. Question → `question_analysis` → hybrid retrieval (Qdrant dense + FTS5 sparse + RRF) → lexical
   rerank → grounded prompt (sources as untrusted data) → answer → `_validate_answer_citations`
   (`pipeline.py:682–742`). **For this DOCX, step 8 fails:** lines 712–716 decode the raw stored
   bytes of a page-less document as UTF-8 text; a DOCX is a ZIP, so every quote is "not found" and
   the answer is replaced by «تعذّر التحقق من استشهادات الإجابة مقابل النص الأصلي».

## 3. Document formats

| Format | Verdict | Evidence |
|---|---|---|
| TXT | PASS | UTF-8, cp1256, UTF-16; empty/whitespace rejected; fidelity 0.999–1.000 |
| DOCX | PARTIAL | Extraction correct (harakat 343/343); tables moved to the end (fidelity 0.80–0.91); **question answering broken** (§2 step 8) |
| DOC | FAIL | 7/7 genuine Word 97-2003 files fail on Windows: `NamedTemporaryFile` still open when antiword runs (`parsers.py:270–290`); antiword is called without `-m UTF-8.txt`, relying on the locale. Linux/Docker path unverified |
| PDF (Hindawi-style Arabic books) | PASS | CER 0.73 % / DER 1.16 % held-out; 4 regression books ingest cleanly |
| PDF (other layouts) | PARTIAL | See §5 |
| Invalid files | PASS (one gap) | Clear errors for unknown extensions, corrupt PDF/DOCX; a truncated PDF is accepted silently |

## 4. Content understanding

- Summaries, key concepts and central ideas are produced by the LLM from document sections, with
  evidence quotes, and were correct for the vocalized TXT story in the UI.
- Answers cite numbered sources; unanswerable questions are refused; prompt injection embedded in a
  document was ignored (live test).
- Language detection returns `ar`, `mixed`, `other` or `unknown`; English documents are labelled
  `other` (P2).
- Front-matter exclusion (`document_analysis.py:192`, `summarization.py:57`) removes every section of
  documents whose blocks were all classified as front matter (§5), so their analysis fails with
  "document has no content sections".

## 5. Generic PDF and Arabic findings (outside the tuned book layout)

The glyph-layout engine was tuned on one publisher's books and performs very well there. It was not
redesigned during this audit, and the defects below are reproducible with files in
`benchmarks/audit_2026-12-01/test_documents/`:

1. **Front-matter misclassification (P1).** In every non-Hindawi PDF tested — 7 Word-generated PDFs,
   an unseen 2-page Arabic PDF and a 151-page English slide deck — 100 % of chunks were labelled
   `front_matter` (`cover`/`title_page`). Retrieval still works, but summaries, concepts and central
   idea become unavailable. Expected fix: only treat the first pages as candidates for front matter
   and require positive evidence (title-page or copyright patterns) before excluding body text.
2. **Word-generated Arabic PDF shaping (P1).** Lam-alef ligatures and stacked diacritics are
   reconstructed incorrectly (`لِأَخِيهِ` → `أَلِخِيهِ`, `بِلَادٍ` → `بِ الَدٍ`, 22 of 343 marks lost), page 2
   flagged "needs review". Mixed Arabic–English Word PDF fidelity is 0.642 (bidi order of embedded
   Latin runs and punctuation).
3. **Heading detection (P1).** Headings in Word PDFs and TXT (`الفصل الأول`, `Abstract`,
   `1. Introduction`) are not detected, so automatic chunking falls back to fixed (6 of the 6
   selection misses in §6).
4. **Slides (P1).** 43 of 151 clean English pages flagged "needs review" (false "glued words"
   warning); slide titles classified as header/footer and dropped; 9.5 % of vocabulary not indexed.
5. **Scanned PDFs (OPTIONAL).** OCR is off by default; image-only pages are rejected or marked
   unresolved with a clear message. OCR engines exist under `benchmarks/ocr/` but were not verified
   in the app.

Any fix must keep `tests/` green and re-run `benchmarks/ocr/run_ocr_benchmark.py` against the
held-out references so the book-layout CER does not regress.

## 6. Chunking

- Both strategies exist and are selected automatically from document structure, never from the
  filename (PASS for existence and principle).
- Selection accuracy 11/17 scenarios; every miss is a missed heading (§5.3).
- On a 6-topic document, dynamic chunking produced 0 topic-mixing chunks vs 3/6 for fixed, boundary
  similarity 0.16 vs 0.765, and no duplication (fixed 4.7 %) — dynamic chunking demonstrably
  improves semantic coherence when headings are found.
- Dynamic chunking over-fragments short structured documents (99–314-character chunks), because
  `min_chars` is not enforced across headings (P2). Chunk size is not configurable from the UI or
  environment (P2).

## 7. Storage (SQL and Qdrant)

- SQLite schema: `documents`, `document_pages`, `chunks`, FTS5 index; FK with `ON DELETE CASCADE`;
  integrity and FK checks clean. Structured queries by language, media type, semantic type, page and
  section all work (PASS).
- Qdrant: 384-d cosine collection, point id = SQL chunk id, payload linking back to SQL; restart
  persistence verified; Qdrant Cloud holds 371 = 371 vectors, synchronized (PASS).
- Consistency: SQL is written first, vectors second; a vector failure leaves the SQL row and is
  detected by the health tab (`out_of_sync`), and re-upload repairs it. There is no transactional
  rollback, no explicit `status` column and no delete API (P2).
- Re-uploading the same bytes under another name overwrites the stored name (P2).

## 8. RAG, benchmarks and metrics

- Retrieval benchmark reproduces: dynamic hybrid+rerank MRR 0.663, Hit@5 1.0, nDCG@10 0.710 — but
  on **n = 15** development items from one Arabic literary set, and the four source books are not in
  the repository, so a clean checkout reports retrieval `invalid` (P1).
- The README benchmark (`benchmark --seed-samples`) ranks 2 chunks; its MRR 1.0 is trivial and its
  `peak_benchmark_memory_mb` (0.205) excludes the model (~1.2 GB) (P1, misleading).
- Answer benchmark (local) correctness 0.615, citation accuracy 0.944, unanswerable 0.909.
- Missing from the benchmark suite: memory/throughput/scalability (measured only in this audit),
  a chunk semantic-coherence metric (only "ends with punctuation" in `benchmark.py:64`), and Arabic
  ranking items outside the dev set (P1).
- Groundedness is lexical overlap and under-scores paraphrased answers (P2).

## 9. Evaluation against the seven upstream criteria

Rubric (disclosed): each criterion scored 0–4 from the verified evidence (0 absent, 1 broken,
2 partial, 3 works with minor gaps, 4 complete and verified).

| # | Criterion | Score | Basis |
|---|---|---:|---|
| 1 | Functionality (all requirements met) | 2 | Most features work; DOC fails, DOCX QA broken, no online demo |
| 2 | Code quality | 3 | Modular package, typed dataclasses, 167 passing tests; CI lint red, `app.py` 1,520 lines, two runtime defects not covered by tests |
| 3 | Arabic support (text and diacritics) | 3 | 0.73 % CER / 1.16 % DER on held-out book pages; diacritic-insensitive search; Word-PDF shaping defects |
| 4 | Intelligent chunking | 3 | Two strategies, structure-based selection, measurable coherence gain; heading detection misses (11/17) |
| 5 | Benchmark quality | 2 | Retrieval/answer/OCR benchmarks exist; small n, not reproducible from repo, no memory/scale/coherence |
| 6 | Architecture (well-designed, scalable) | 3 | SQL + Qdrant linked by id with health checks and cloud sync; hybrid retrieval; latency flat to 4,025 vectors; no delete/rollback, single shared store |
| 7 | Documentation | 2 | Extensive reports and good comments; stale/inconsistent numbers, no performance section, no demo URL |

Total 18 / 28. This is an engineering assessment, not Pyxon AI's grading.

## 10. Security review

| Check | Result |
|---|---|
| Secrets in files to be committed | none found (only a fake test key); `.env` is git-ignored |
| Secrets in logs/answers | provider errors are classified and redacted; no key value in UI, diagnostics or logs during live failure tests |
| SSRF | `llm_client.py` blocks private hosts by default (`SEMANTIC_BLOCK_PRIVATE_HOSTS`, optional allow-list); the server key is only sent to the environment-configured base URL |
| Prompt injection | system prompt treats sources as untrusted data; live injection test resisted |
| Upload limits | 25 MB, extension allow-list |
| Error disclosure | the `app.py:783` crash shows a full traceback with local paths (P2; set `client.showErrorDetails=false` in production) |
| Public-demo exposure (P1) | a public deployment would let any visitor spend the server's OpenAI key with no rate limit or budget, and all visitors share one document store with no delete |
| DOC parsing | external `antiword` process on untrusted input; temp file handling must be fixed (§3) |

## 11. README and documentation gaps

1. Benchmark numbers disagree across documents: `PR_DESCRIPTION.md` MRR 0.750, `README.md` MRR
   1.000 (2-chunk seed benchmark), current reproducible ranking MRR 0.663 (n = 15). Use one source,
   state n, split and limitations.
2. No online demo URL; `render.yaml` uses the free plan, whose documented 512 MB is below the measured
   1.2–1.5 GB peak.
3. `PR_DESCRIPTION.md` has placeholder contact and demo fields.
4. The README does not document: DOC needs `antiword` with a UTF-8 locale; the four benchmark books
   are not committed (how to obtain them); OCR is off by default; English is reported as `other`.
5. Memory, throughput and scalability figures are absent (use FINAL_TEST_REPORT §10).
6. The Dockerfile does not copy `benchmarks/`, so the benchmark tab is empty in the container.
7. Hardware, model versions and exact commands should accompany every reported metric.

## 12. Prioritized findings

### P0 — blocks submission

Items 4–6 and the CI lint failure (P1 item 8) were fixed after the audit; see
SUBMISSION_READINESS_REPORT §7 and FINAL_TEST_REPORT §12.

1. No online demo URL (deployment not done).
2. Code not committed; no fork; no pull request.
3. Contact information missing from the PR (must be supplied by the candidate).
4. DOCX question answering rejected by citation validation (`pipeline.py:712–716`).
5. DOC parsing fails on Windows and is unverified on Linux/Docker (`parsers.py:270–290`).
6. Streamlit crash after document analysis (`app.py:781–783`, dict passed to `safe_arabic`).
7. Upstream deadline (2026-02-02) passed; acceptance must be confirmed with Pyxon AI.

### P1 — major
1. Non-book PDFs fully classified as front matter → no summaries/concepts (§5.1).
2. Word-generated Arabic PDF ligature/diacritic and bidi defects (§5.2).
3. Heading detection in TXT/Word PDFs → selection 11/17 (§5.3).
4. Slide decks: false review flags, titles dropped (§5.4).
5. Benchmark suite lacks memory, throughput, scalability and coherence metrics; memory metric misleading.
6. Ranking benchmark n = 15, development-only, not reproducible from the repository.
7. Inconsistent/stale numbers across README and PR description.
8. CI red: `ruff check` I001 in `scripts/refresh_key_concepts.py`.
9. Public demo: unbounded spend on the server API key, shared store.
10. Docker image omits `benchmarks/`.
11. Dense retrieval weak for short Arabic queries (hybrid compensates).
12. Hosting tier RAM (512 MB) below measured need.

### P2 — minor
DOCX table order; over-fragmentation of short structured documents; attached `و` not normalized;
truncated PDF accepted silently; English labelled `other`; traceback shown in UI; name overwrite on
duplicate upload; no delete API / status column; `ruff format --check` failure; chunk size not
configurable; lexical groundedness evaluator.

### P3 — optional
Graph RAG and RAPTOR not implemented; OCR providers present but unverified in the app; no
cross-encoder reranker; no GPU inference path.
