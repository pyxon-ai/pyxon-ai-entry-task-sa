# Requirements Traceability Matrix

Audit date: 2026-12-01 · Branch `codex/pyxon-rag-solution` (working tree, mostly uncommitted) ·
Assignment source: upstream `pyxon-ai/pyxon-ai-entry-task-sa` README at commit
`84f6fd571e4176f056b1dde01aad0c438bbac561` (2026-01-31), retrieved with `gh api` independently of
the local README. The hiring email was not available to the auditor; its items were taken from the
audit brief and mapped to the same rows.

Status legend: **PASS** implemented and functionally verified · **PARTIAL** implemented but
incomplete or insufficiently validated · **FAIL** missing or not working · **BLOCKED** cannot be
verified or completed without an external input · **OPTIONAL** not required.
Severity: P0 submission blocker · P1 major weakness · P2 improvement · P3 optional.

Evidence files are in `benchmarks/audit_2026-12-01/evidence/`; commands are listed in
`docs/FINAL_TEST_REPORT.md`. Line numbers refer to the current working tree.

## Mandatory requirements

| ID | Requirement | Source | Implementation (file · symbol · lines) | Automated test | Functional validation | Observed result | Status | Sev. | Remaining work |
|---|---|---|---|---|---|---|---|---|---|
| R01 | Read PDF files | README §1 "Read multiple file formats" | `parsers.py` · `DocumentParser.native_pdf_pages` · 147–249; `pdf_layout.py`; `extraction.py` | `test_parsers.py`, `test_layout_structure.py`, `test_extraction.py` | `audit_formats.py` over 7 Word-generated PDFs, 4 Hindawi PDFs, 1 unseen Arabic PDF, 1 English slide deck, scanned/mixed/corrupt PDFs | Born-digital English PDFs: text fidelity 1.000. Hindawi Arabic PDFs: CER 0.73 % (held-out). Word-generated Arabic PDF: fidelity 0.923, lam-alef ligatures broken; mixed AR/EN PDF: fidelity 0.642 (bidi order). Image-only PDF rejected ("No extractable text") because OCR is off by default. Every non-Hindawi PDF had 100 % of chunks labelled `front_matter`. | PARTIAL | P1 | Fix generic-PDF layout classification and Word-PDF ligature/bidi defects (see FINAL_COMPLIANCE_AUDIT §5). |
| R02 | Read legacy binary DOC | README §1 "DOC/DOCX files"; hiring email | `parsers.py` · `DocumentParser._doc` · 270–290 (antiword subprocess) | none for a real `.doc` | 7 genuine Word 97-2003 `.doc` files (OLE2 header `d0cf11e0`, saved by Microsoft Word 16) | 7/7 fail on Windows: `I can't open '...tmp.doc' for reading` (the `NamedTemporaryFile` handle is still open, line 277). antiword itself extracts Arabic with harakat correctly only under a UTF-8 locale; under the C locale it prints `????` (the code passes no `-m UTF-8.txt`). Docker/Linux path not verifiable: Docker engine not running. | FAIL | P0 | Close the temp file before calling antiword (or pass bytes via stdin), pass `-m UTF-8.txt`, add a real `.doc` fixture test, verify in the Docker image. |
| R03 | Read DOCX files | README §1 | `parsers.py` · `_docx` · 251–267 | `test_parsers.py` | 7 DOCX files (Arabic vocalized, Arabic plain, English technical, scientific, mixed, form, report) | All ingested; harakat 343/343 preserved; fidelity 1.000 except where tables exist (0.80–0.91) because tables are appended after all paragraphs, losing their position. | PASS | P2 | Iterate the document body in order so tables stay in place. |
| R04 | Read TXT files | README §1 | `parsers.py` · `_txt` · 140–145 (charset-normalizer) | `test_parsers.py` | 7 UTF-8 TXT, cp1256 TXT, UTF-16 TXT, empty, whitespace-only | All valid files ingested with fidelity ≈1.000; cp1256 and UTF-16 decoded; empty and whitespace-only rejected with explicit errors. | PASS | – | – |
| R05 | Analyze and understand semantic content | README §1 "Content Understanding" | `document_analysis.py` · `HierarchicalDocumentAnalyzer` · 328+; `semantic.py` · `SemanticAnalyzer` · 187+ | `test_semantic.py` (mocked), `test_live_provider.py` (live) | Live `gpt-5.4-mini` on DOCX/TXT/PDF; UI journey with a vocalized Arabic TXT | DOCX/TXT: analysis `complete`/`partial` with correct summary and central idea (verified in UI). Every non-Hindawi PDF: `schema_validation_failed: document has no content sections` because all chunks are `front_matter` (document_analysis.py:192). Local mode only produces keyword lists. | PARTIAL | P1 | Same fix as R01 (front-matter classification), then re-verify PDF analysis. |
| R06 | Identify document structure | README §1 | `structure.py` · `classify_document` · 63+; `analysis.py` · `ContentAnalyzer.analyze` · 325–373 | `test_layout_structure.py` | `audit_chunking.py` (17 scenarios) | Headings detected in DOCX (style-based) and Hindawi PDFs (4–98 headings). 0 headings detected in TXT chapter/section headings and in all Word-generated PDFs; slide titles in the lecture PDF classified as header/footer and dropped. | PARTIAL | P1 | Generic heading heuristics for TXT/PDF; restrict the Hindawi layout profile to matching documents. |
| R07 | Identify topics and key concepts | README §1 | `document_analysis.py` (LLM concepts with evidence); `analysis.py` · `_key_concepts` · 376+ (local keyphrases) | `test_semantic.py`, `test_intents_summarization.py` | Live analysis + UI journey | LLM concepts are meaningful and evidence-backed (e.g. «العلم والمعرفة», «التجارة والشراء»). Local key concepts are frequency keyphrases (live store: "the room", "bear near"). Unavailable for non-Hindawi PDFs (R05). | PARTIAL | P2 | Label local output as keywords in the UI; fix R05. |
| R08 | Automatically choose fixed vs dynamic from content | README §1 "Intelligent Chunking" | `analysis.py` · `ContentAnalyzer.analyze` · 343–357 (score: headings ≥2 → +2, length CV ≥0.9 → +1, table → +1, ≥20 blocks → +1; dynamic if ≥2) | `test_pipeline_storage_retrieval.py` (routing) | `audit_chunking.py`, 17 scenarios | Decision is content-based (never filename/extension). Correct in 11/17 scenarios; all 6 misses are documents whose headings were not detected (TXT and Word PDFs → fixed instead of dynamic). Reports and forms correctly → fixed. | PARTIAL | P1 | Improve heading detection (R06); add a selection test per scenario. |
| R09 | Fixed chunking | README §1 | `chunking.py` · `IntelligentChunker` · 74–135 (`target_chars=1400`, `overlap_chars=180`, sentence-boundary split 192–208, overlap 210–228) | `test_pipeline_storage_retrieval.py`, `test_ingestion_stages.py` | Forced-fixed comparison on 17 scenarios | Stable ordering, 0 broken word starts, vocabulary coverage 1.000 on text documents, overlap only applied at size splits (duplication 4.7 % on the 6-topic document). Size/overlap configurable in code only (no env/UI setting). | PASS | P2 | Expose size/overlap via configuration. |
| R10 | Dynamic chunking | README §1 | `chunking.py` · `_units` · 143–190 (closes at headings/sections), `_merge_short_units` · 230–267 | same | 6-topic mixed document, Hindawi books | 6-topic document: dynamic mixed 0/6 chunks across topics vs fixed 3/6; adjacent-chunk boundary similarity 0.16 vs 0.765; 100 % of chunks end on a sentence. Small documents fragment (scientific DOCX: 5 chunks of 99–314 chars). | PASS | P2 | Merge sub-minimum sections across headings in short documents. |
| R11 | Store chunks in a vector database | README §1 "Storage" | `storage.py` · `VectorStore` · 463–577 (Qdrant, cosine, 384-d, point id = chunk id) | `test_database_health.py` (real embedded Qdrant) | Isolated ingestion of 31 docs; restart; Qdrant Cloud read-only health | Isolated: 368 vectors = 368 SQL chunks, 0 missing/orphaned/stale/duplicate, synchronized; persistence after reopen verified; self-retrieval rank 1. Cloud: 371 = 371, synchronized, search 116 ms. | PASS | – | – |
| R12 | Store metadata and structured information in SQL | README §1 "Storage" | `storage.py` · `SQLStore` · 26–460 (documents, chunks, document_pages, semantic_analyses, FTS5) | `test_pipeline_storage_retrieval.py`, `test_ingestion_stages.py` | `audit_db.py` structured queries | Integrity `ok`, 0 FK violations, `ON DELETE CASCADE`; queries by language, media type, semantic type, chunks per document/page/section, strategy statistics all return correct rows. Single transaction per save. No document-delete API; no explicit processing-status column. | PASS | P2 | Add delete/re-index API and a status column. |
| R13 | Full support for Arabic text | README §1 "Arabic Language Support" | `arabic.py`, `pdf_layout.py`, `extraction.py` | `test_arabic.py`, `test_layout_structure.py` | Hindawi CER benchmark; Word-generated Arabic PDF/DOCX/TXT; unseen Arabic PDF | Hindawi PDFs: CER 0.73 % / WER 0.66 % (no diacritics) held-out. Word-generated Arabic PDF: lam-alef broken («لِأَخِيهِ» → «أَلِخِيهِ», «بِلَادٍ» → «بِ الَدٍ»), stacked marks in headings. Arabic DOC not verifiable in the app path (R02). | PARTIAL | P1 | Fix Word-PDF ligature reconstruction without regressing the Hindawi CER. |
| R14 | Support Arabic diacritics (harakat) | README §1 | `arabic.py` · `strip_diacritics` 60, `normalize_for_search` 67; source text preserved, normalized copy for retrieval | `test_arabic.py` | DOCX/TXT harakat counts; DER benchmark; vocalized vs plain queries | Harakat preserved 343/343 in DOCX/TXT; DER 1.16 % held-out on Hindawi pages; vocalized and plain queries both rank the target first with sparse/hybrid search; stored citations keep harakat. Word-PDF headings lose/stack marks (counted under R13). | PASS | – | – |
| R15 | Proper encoding and directionality | README §1 | `parsers.py` `_txt`; `pdf_layout.py` (visual→logical order) | `test_arabic.py` | cp1256/UTF-16 TXT; mixed AR/EN Word PDF | Encodings handled. Mixed-direction PDF lines are reordered incorrectly: embedded English runs and sentence-final punctuation land at the wrong end («.لكل طلب», "Authorization يجب ..."). UI is RTL. | PARTIAL | P1 | Apply the Unicode bidi algorithm per line for mixed runs. |
| R16 | Benchmark: retrieval accuracy | README §2 | `rag_benchmark.py` (P/R/Hit/MRR/nDCG@1,3,5,10, chunk-id-independent qrels); `benchmark.py` | `test_benchmark_metrics.py`, `test_rag_benchmark.py` | Re-ran `rag_benchmark --mode isolated --chunking fixed,dynamic,auto` | Reproduced: hybrid+rerank, dynamic: MRR 0.663, Hit@5 1.000, nDCG@10 0.710 (n = 15). All 15 ranking items are Arabic literary from the development split; held-out documents are single-chunk. From a clean checkout the ranking benchmark is `invalid` (books not in repo). | PARTIAL | P1 | Add redistributable multi-chunk held-out documents with annotations (EN + AR). |
| R17 | Benchmark: chunking quality / semantic coherence | README §2 | `benchmark.py` · `chunk_boundary_score` · 64–68 (share of chunks ending in punctuation) | `test_benchmark_metrics.py` | `audit_chunking.py` (coverage, duplication, sentence completeness, topic mixing, embedding coherence) | The suite measures sentence endings only. Semantic coherence is measured only by the audit harness (not integrated). | PARTIAL | P1 | Integrate coverage/topic-mixing/boundary-similarity metrics into the suite and README. |
| R18 | Benchmark: processing speed | README §2 | `rag_benchmark.py` (retrieval/answer latency); per-stage timings in `pipeline.ingest` 140–160 | `test_ingestion_stages.py` | `audit_formats.py`, `audit_scale.py` | Retrieval latency is in the suite; ingestion throughput (10–17 chunks/s) and per-format extraction times were measured only by the audit. | PARTIAL | P2 | Add an ingestion-speed benchmark command. |
| R19 | Benchmark: memory usage | README §2 | `benchmark.py` · tracemalloc `peak_benchmark_memory_mb` | – | README benchmark in clean copy; `audit_scale.py` (psutil RSS) | Suite reports 0.205 MB (Python allocations during queries only), which excludes the ~1.2 GB embedding model — misleading. Measured RSS: 1.21 GB after model load, peak 1.46 GB. | FAIL | P1 | Report process RSS (cold/peak) in the suite and README. |
| R20 | Benchmark: scalability | README §2 | none in the suite | – | `audit_scale.py` (3 → 4,025 vectors) | No scalability benchmark or documented results in the project. Audit measurement: hybrid+rerank p50 37–87 ms up to 4,025 vectors; ingestion dominated by embedding. | FAIL | P1 | Adopt the audit scale script as a suite command and document results/limits. |
| R21 | Arabic-specific tests | README §2 | `benchmarks/ocr/run_ocr_benchmark.py`, `ocr_eval.py`; `heldout_ar_vocalized.json`; `test_arabic.py` | `test_arabic.py` | Re-ran CER/WER/DER on 10 pages; diacritic query pairs | Native glyph engine held-out: CER 0.73 %, CER-no-diacritics 0.15 %, WER-no-diacritics 0.66 %, DER 1.16 %, word-boundary recall 0.996, reading-order error 0. References are AI-transcribed, **not human-verified**; all pages from one publisher. | PASS | P2 | Add human-verified references from another publisher. |
| R22 | RAG connects to an LLM for QA | README §3 | `llm_client.py`; `semantic.py` · `answer` 272, `_remote_answer` 308 | `test_llm_client.py` (mocked), `test_live_provider.py` (live) | `RUN_LIVE_TESTS=1` (2 passed); 17 live questions; UI chat | Live `gpt-5.4-mini` answers with citations; unanswerables refused; prompt injection resisted; invalid model/key/host classified and fall back to local mode without leaking keys. | PASS | – | – |
| R23 | RAG uses the vector DB for semantic retrieval | README §3 | `retrieval.py` · `HybridRetriever.search` 94–186; `storage.py` · `VectorStore.search` 558 | `test_database_health.py` | Dense-only provenance check; health search test | Dense results carry Qdrant ranks; empty collection is traced (`dense_degraded`) and warned; Qdrant failure raises instead of silently falling back. | PASS | – | – |
| R24 | RAG uses the SQL DB for structured queries | README §3 | `storage.py` · `sparse_search` 283 (FTS5); `pipeline.py` · `_metadata_answer` 848 | `test_pipeline_storage_retrieval.py` | Metadata question in live run; SQL queries in `audit_db.py` | SQL drives sparse retrieval, page/span provenance, citation validation and metadata answers. There is no structured-query path (e.g. "list Arabic documents", filters by type/page) reachable from the question interface. | PARTIAL | P2 | Add a small structured-query intent (filters by language/type/page) or document the boundary. |
| R25 | Grounded QA over every supported format (derived from §1 + §3) | README §1, §3 | `pipeline.py` · `_validate_answer_citations` 682–742 | none end-to-end for DOCX/DOC | Same questions over TXT, PDF and DOCX copies, local and live | TXT and PDF answer correctly. **Every cited DOCX answer is rejected** ("تعذّر التحقق من استشهادات الإجابة") in both local and generative mode: for page-less documents the validator searches the chunk text inside the raw file bytes decoded as UTF-8 (712–716); a DOCX is a ZIP archive. Same path affects DOC and non-UTF-8 TXT. | FAIL | P0 | Validate page-less spans against the stored parsed text, add an end-to-end DOCX QA test. |
| R26 | Fork the repository | README "Submission Guidelines" 1 | – | – | `git remote -v`; `gh api repos/AbdlrhmanDev/pyxon-ai-entry-task-sa` | `origin` points to the upstream repository; no fork exists on the account (HTTP 404). Only `README.md` is tracked; all implementation files are untracked. | FAIL | P0 | Fork, commit and push (on your authorization). |
| R27 | Working online demo | README "Submission Guidelines" 3; hiring email | `Dockerfile`, `render.yaml` | – | Searched README, PR draft, render config | No deployment URL exists. `render.yaml` targets the free plan; measured RSS 1.2–1.5 GB exceeds a 512 MB instance. Docker image omits `benchmarks/`. | FAIL | P0 | Deploy (see SUBMISSION_READINESS_REPORT §5). |
| R28 | Demo lets reviewers test sample documents incl. Arabic with harakat and see chunking + retrieval | README "Note" under PR template | `app.py` upload 570–576; chunk preview 968; benchmark tab 1279 | – | Isolated UI journey | Locally: upload → strategy → summary → chunk preview → cited answer → DB health works for TXT. No sample picker (files must be uploaded manually). After a successful LLM analysis the session crashes (`app.py:781–783`, dict passed to `safe_arabic`), hiding all later tabs. Benchmark tab on a fresh store: "0 of 79 measurable". No online deployment. | FAIL | P0 | Fix the crash, add sample selection, ship benchmark data in the image, deploy. |
| R29 | Create the Pull Request | README "Submission Guidelines" 4 | – | – | – | Not created (not authorized; prerequisites R26, R27, R30 open). | BLOCKED | P0 | Create after authorization. |
| R30 | PR: contact information (required) | PR template | `PR_DESCRIPTION.md` | – | – | Placeholder "REPLACE BEFORE SUBMISSION". The auditor did not insert contact details. | BLOCKED | P0 | You provide the email/phone to publish. |
| R31 | PR: demo link (required) | PR template | `PR_DESCRIPTION.md` | – | – | Placeholder "REPLACE AFTER DEPLOYMENT". | FAIL | P0 | Depends on R27. |
| R32 | PR: clear description of what was implemented | Submission guidelines | `PR_DESCRIPTION.md`; `docs/PR_DESCRIPTION.md` (new) | – | Review | Existing PR description is outdated (4-query benchmark, no OpenAI/hybrid answer layer). New draft prepared. | PARTIAL | P2 | Review and adopt the new draft. |
| R33 | PR: architecture decisions and trade-offs | Submission guidelines; hiring email | `README.md` "Decisions and trade-offs" 251–259; new draft | – | Review | Present and accurate. | PASS | – | – |
| R34 | PR: how to run | Submission guidelines | `README.md` "Quick start" 44–68 | – | Clean-room install with uv in a copy without `.env`/`data/` | Install + 167 tests pass in 2 min; app starts. Missing: Windows note for DOC, OpenAI setup section, benchmark data prerequisites. | PARTIAL | P2 | Update README. |
| R35 | PR: benchmark results | Submission guidelines; hiring email | `README.md` 207–240; `PR_DESCRIPTION.md` | – | Re-ran benchmarks | README shows a 2-document/4-query run (MRR 1.000, every document one chunk); PR shows MRR 0.750; current dataset benchmark gives 0.663 (n = 15). Numbers are inconsistent and the README omits sample sizes for the main benchmark. | PARTIAL | P1 | Publish one consistent table with n, datasets and limitations (draft provided). |
| R36 | PR: limitations and future improvements | Submission guidelines | README "Security and limitations"; reports | – | Review | Present. | PASS | – | Update with audit findings. |
| R37 | PR: questions and assumptions | Submission guidelines; hiring email | README "Assumptions and reviewer questions" 320–327 | – | Review | Present. | PASS | – | – |
| R38 | Documentation: clear README and code comments | Evaluation criterion 7; hiring email | `README.md`, `docs/*.md` | – | Review against code and measurements | Thorough reports exist, but the README lacks performance/memory/scalability results and an OpenAI configuration section, and its benchmark section is stale. Code comments are good. | PARTIAL | P1 | Update README (see FINAL_COMPLIANCE_AUDIT §11). |
| R39 | Code quality: clean, maintainable, CI-green | Evaluation criterion 2 | `.github/workflows/ci.yml`; `pyproject.toml` | 167 passed, 3 skipped | `ruff check .`, `ruff format --check .` | Tests pass (also in a clean environment). `ruff check .` fails (import order in `scripts/refresh_key_concepts.py`) — the CI job would fail; `ruff format --check` flags `benchmarks/ocr/summarize.py`. | PARTIAL | P1 | `ruff check --fix` and `ruff format`. |
| R40 | Submission deadline | README "Deadline" | – | – | Date comparison | README deadline: Monday 2 February 2026, 13:00 Amman. Audit date 2026-12-01. The hiring email's deadline was not available to the auditor; whether the README date still applies must be confirmed. | BLOCKED | P0 | Confirm the current deadline with Pyxon AI. |

## Optional enhancements (not counted as mandatory)

| ID | Enhancement | Implementation | Observed | Status |
|---|---|---|---|---|
| O1 | Graph RAG | none | Not implemented. | OPTIONAL (absent) |
| O2 | RAPTOR | `document_analysis.py` hierarchical map → reduce summarization | Hierarchical summarization of sections, **not** RAPTOR (no recursive clustering, no tree-organized retrieval). | OPTIONAL (absent; do not claim) |
| O3 | Hybrid retrieval | `retrieval.py` (dense + FTS5 BM25 + RRF, lexical-coverage rerank) | Verified; best configuration in the benchmark. | OPTIONAL (implemented, verified) |
| O4 | OCR for scanned PDFs | `extraction.py` providers (Nuqta, Paddle, Falcon, Qari, Mistral) | Not executed in this audit (native mode default); image-only PDFs are rejected with an explicit error. | OPTIONAL (implemented, not verified here) |

## Counts

Denominator: the 40 mandatory rows above (R01–R40).

| Status | Count | IDs |
|---|---:|---|
| PASS | 13 | R03, R04, R09, R10, R11, R12, R14, R21, R22, R23, R33, R36, R37 |
| PARTIAL | 16 | R01, R05, R06, R07, R08, R13, R15, R16, R17, R18, R24, R32, R34, R35, R38, R39 |
| FAIL | 8 | R02, R19, R20, R25, R26, R27, R28, R31 |
| BLOCKED | 3 | R29, R30, R40 |

Pass rate: 13 / 40 = 32.5 % fully verified; 29 / 40 = 72.5 % implemented at least partially.

## Post-audit remediation (2026-12-01, same day)

The table above is the audit snapshot. Three P0 defects and the CI lint failure were then fixed and
re-verified (see FINAL_TEST_REPORT §12):

| ID | Before | After | Change |
|---|---|---|---|
| R02 | FAIL | PARTIAL (P1) | DOC: temp file closed before antiword runs, `-m UTF-8.txt` passed, wrapped lines rejoined. 7/7 genuine `.doc` files ingest on Windows with harakat; live answers cited. Docker image still unverified. |
| R25 | FAIL | PASS | Page-less citations are validated against the re-parsed source blocks instead of raw bytes. DOCX, DOC and cp1256 TXT answers verified live with valid citations. |
| R28 | FAIL | FAIL (P0) | UI crash fixed (`evidence_quotes` helper) and verified in the browser; still no deployment and no sample picker. |
| R39 | PARTIAL | PASS | `ruff check .` and `ruff format --check .` clean; 174 passed, 3 skipped. |

Counts after remediation: **PASS 15 · PARTIAL 16 · FAIL 6 · BLOCKED 3** (15 / 40 = 37.5 % fully
verified; 31 / 40 = 77.5 % at least partial). Remaining FAIL: R19, R20, R26, R27, R28, R31.

## Remediation round 2 (2026-12-01)

Further fixes, verified in FINAL_TEST_REPORT §13:

| ID | Before | After | Change |
|---|---|---|---|
| R06 | PARTIAL | PASS | Front matter capped and detected only before the first content page (Word PDFs and the unseen PDF: 0 front-matter pages); landscape slide decks keep slide titles; headings detected for section names, ALL CAPS and Title Case lines, and diacritized chapter words. |
| R17 | PARTIAL | PASS | Short units merge across sections up to the target size (chunk selection 17/17 vs 11/17); `scale_benchmark` reports boundary score, size percentiles and fragment ratio per step. |
| R18 | PARTIAL | PASS | `python -m pyxon_parser.scale_benchmark` measures ingestion throughput and per-stage time; results in README. |
| R19 | FAIL | PASS | `benchmark.py` reports process RSS (`process_rss_peak_mb`, model included); README: 1209 MB after model load, 1362 MB peak. |
| R20 | FAIL | PASS | Scale benchmark grows to 1,968 vectors: hybrid+rerank p95 40-74 ms, reopen 0.21 s; README table. |
| R28 | FAIL | FAIL (P0) | Sample picker (Arabic vocalized PDF/DOC/DOCX, English PDF/DOCX, mixed DOCX), document delete and demo isolation added and verified in the browser; still no public deployment. |
| R34 | PARTIAL | PASS | README covers demo mode, chunk settings, samples and the benchmark commands. |
| R38 | PARTIAL | PASS | README gains performance/memory/scalability results and configuration. |

Also fixed without a status change: Arabic clitic search (R24, sparse MRR 0.584 -> 0.624);
Word-PDF lam-alef label swap (R13; some harakat in Word headings still missing); English detected as
`en`; DOCX tables kept in reading order; truncated PDFs flagged; re-uploads keep previous names;
Render plan set to 2 GB with demo safeguards (R27, still not deployed).

Counts after round 2: **PASS 22 · PARTIAL 11 · FAIL 4 · BLOCKED 3** (22 / 40 = 55 % fully verified;
33 / 40 = 82.5 % at least partial). Remaining FAIL: R26 fork, R27 online demo, R28 demo for
reviewers, R31 demo link. All four depend on actions outside the code (fork, hosting account).

## Final round (round 3, 2026-12-01)

Evidence: [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md),
[PERFORMANCE_AND_SCALABILITY_REPORT.md](PERFORMANCE_AND_SCALABILITY_REPORT.md),
[ARABIC_HARAKAT_COMPLIANCE.md](ARABIC_HARAKAT_COMPLIANCE.md),
[SECURITY_REVIEW.md](SECURITY_REVIEW.md), and the `2026-12-01_r3*` files in `benchmarks/results/`.

| ID | Before | After | Change and evidence |
|---|---|---|---|
| R05 | PARTIAL | PARTIAL (P2) | Semantic analysis runs on Word-generated PDFs since the round-2 front-matter fix. It is a separate, visible stage after indexing, with cache-hit reuse (0 requests). It was verified in the UI on the 2-page vocalized PDF. Status there is *partial*, because unverifiable elements are rejected by design. Local mode still gives keywords only. |
| R08 | PARTIAL | PASS | Selection measured on 18 documents: books → dynamic; uniform texts → fixed; structured samples → dynamic (`2026-12-01_r3_chunking_quality.json`). Earlier audit: 17/17 scenarios. |
| R13 | PARTIAL | PARTIAL (P2) | Word-PDF heading harakat fixed (DER 0.071 → 0.0022, mark F1 0.997). Suspected book defects («ثُمَ», «وَبَعَثتْ», «إِليْها») verified against the page image as faithful to a partially vocalized source. Open: neutral punctuation and table-cell order in Word PDFs (reading-order engine, out of scope). |
| R16 | PARTIAL | PASS | Preflight was *partial* (44 dataset-mismatch exclusions) because the held-out fixtures were not in the live index. The isolated run ingests all 12 documents: 79/79 valid. P/R/Hit/nDCG@1,3,5,10, MRR and latency for fixed/dynamic/auto × dense/sparse/hybrid/hybrid+rerank. Breakdowns by genre, language, question type, vocalization and split. n = 15 at the production chunk size, n = 58 at 400 chars (English and Arabic held-out included). |
| R17 | PASS | PASS | New `scripts/chunking_quality.py`: coverage 1.000 (0 lost characters), 0 provenance errors, 0 mid-word boundaries on 18 documents. The 94 → 87 chunk change is explained by the cross-section merge (ablation reproduces 94). |
| R18 | PASS | PASS | The UI showed the indexing time as "processing time" while the semantic stage ran separately. Fixed: time to retrieval readiness, semantic time, total, per-stage times, cache and vector-reuse status, and six processing states. Verified in the browser (0.5 s / 16.0 s / 16.4 s, then a cache hit). Repeated cold/warm measurements in `scripts/perf_repeats.py`. |
| R19, R20 | PASS | PASS | Refreshed with 5 repeats per workload (median, min, max, p50, p95; RSS after import / model / peak) and vector growth to 4,000. |
| R22 | PASS | PASS | Causal questions fixed in three places. (1) «ما الأسباب التي أدت إلى…» was routed as general QA. (2) The answer layer silently dropped every source after the 6th. (3) Context lacked the passages before the event. The gazelles answer now includes the stepmother's plot (before: only the immediate cause). Generative benchmark: see BENCHMARK_REPORT §4. |
| R32, R35 | PARTIAL | PASS | `docs/PR_DESCRIPTION.md` follows the upstream template, with one consistent benchmark table (n, datasets, limitations). |
| R26, R27, R28, R31 | FAIL | FAIL (P0) | Unchanged. No fork, no deployment and no demo URL. These need your authorization and a hosting account. |
| R29, R30, R40 | BLOCKED | BLOCKED | Unchanged. PR not created; contact details not provided; deadline not confirmed. |

Counts after round 3: **PASS 26 · PARTIAL 7 · FAIL 4 · BLOCKED 3** (26 / 40 = 65 % fully verified;
33 / 40 = 82.5 % at least partial).

- PARTIAL: R01, R02, R05, R07, R13, R15, R24.
- FAIL: R26, R27, R28, R31. All four depend on actions outside the code.

### Round 3 addendum: Docker verification (2026-12-01)

**R02 (DOC parsing).** The remaining gap was the unverified Docker image. It is now built and tested:
- Inside the container (2 GB memory limit), a genuine `.doc` sample was ingested through `antiword`.
- Its Arabic text with harakat was answered with a citation.

R02 stays PARTIAL only for the reasons recorded earlier, not because of Docker. See
FINAL_SUBMISSION_AUDIT.md section 2a.
