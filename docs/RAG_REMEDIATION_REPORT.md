# RAG remediation report: OpenAI analysis, intents, benchmark, ingestion

Date: 2026-12-01 · Model: `gpt-5.4-mini` via `https://api.openai.com/v1` · Embeddings:
`paraphrase-multilingual-MiniLM-L12-v2`. Nothing here is committed.

All numbers below were produced by code in this repository on 2026-12-01; the raw outputs are in
`benchmarks/results/`. Where a value is undefined it is written **N/A**, never 0.

---

## 1. Root causes (confirmed)

| Symptom | Root cause | Evidence | Fix |
|---|---|---|---|
| «تم تحليل المستند بنجاح» **and** «تعذّرت معالجة المستند» | In `app.py` the status box was marked complete, then suggested-question generation ran **inside the same `try`**. It made up to 12 extra `respond()` calls (model calls in generative mode). Any exception there fell into a bare `except Exception` that printed the failure message and logged nothing. A second latent crash: `stage_labels[stage]` raised `KeyError` for any new progress stage. | Code path (old `app.py` lines 424–494). The specific exception was not recoverable: the old handler logged nothing, and three headless replays of the same documents did not reproduce it. | Ingestion and post-processing are now separate. Every stage has its own status. The optional extras are logged and can never turn a success into a failure. |
| Document analysis has no concepts, central idea or summary, and shows "local mode" | The API calls **succeeded**: on «الملك النجار», 3 requests, 17,412 prompt / 5,541 completion tokens. The *validator* then rejected every concept, because evidence had to be an exact substring and the model wraps quotes in «» or drops diacritics. The resulting `ValueError` was swallowed, the result silently fell back to the local summary, and the UI said "local mode". | Live diagnostic replay of the stored documents (scratch outputs, not committed). | Evidence is located at word level, diacritic- and punctuation-insensitive, and the stored quote is the **source** wording (`document_analysis.locate_quote`). Failures are typed `ProviderError`s, reported in the stage status, never silent. |
| «إيش فكرة الكتاب؟» routed to `general_document_qa` | The old router had no dialect normalisation and only matched MSA phrases such as «الفكرة المحورية». | Old router on 44 calibration questions: 25/44 (table in §5). | `intents.py`: dialect map (إيش/وش/شو → ما, عطني → اعطني), rule sets for the three global intents, and a semantic-prototype layer used only when the rules give `general_document_qa`. |
| Document-wide questions use only 5 chunks | Global questions went through top-K retrieval like factual ones. | `respond()` trace. | `GLOBAL_INTENTS` are answered from the cached hierarchical analysis of the **whole** document, not from top-K (§4). |
| Benchmark retrieval metrics all 0 | `benchmark.DEFAULT_CASES` holds 4 sample-corpus questions («ما عاصمة المملكة العربية السعودية», «أين تقع الرياض», …) whose documents are **not in your library**. With no relevant chunks the metrics are undefined, but they were averaged as 0. Answer accuracy (0.75) rewarded the model's general knowledge (e.g. «الرياض»), not your documents. | Preflight on a copy of the live DB (§6). | A new dataset-driven benchmark (`rag_benchmark.py`) with a preflight that returns `invalid` with **no metrics** instead of zeros. |
| Terminal and console warnings | `use_container_width` is deprecated in Streamlit 1.67. Your terminal also showed an earlier crash: «data\qdrant already accessed by another instance». | Terminal tab output. | All `use_container_width` calls are replaced with `width="stretch"`. In the built-in browser pane (not your Chrome) the console showed **no messages** on load, chat or benchmark. |

## 2. Actual API errors observed

- **No provider HTTP errors occurred.** The benchmark made 82 requests with 0 failures, the 66-page analysis 7 requests with 0 failures, and both live tests passed. The analysis failure was the local validator (§1), not the API.
- **Remote Qdrant returns 403 Forbidden** for the `QDRANT_URL` in `.env`. Your running app uses the embedded store, but **if it restarts with that URL set, vector search will fail**. This is not fixed in code, because it is a configuration decision: remove `QDRANT_URL` or fix its credentials.
- Error taxonomy now in place (`llm_client.py`), with an Arabic message for every kind and the sanitised detail kept collapsed in the UI. The kinds are:
  `invalid_api_key`, `permission_denied`, `model_unavailable`, `unsupported_parameter` (the parameter is dropped and the request retried once), `rate_limited`, `insufficient_quota`, `timeout`, `context_too_long`, `invalid_structured_response`, `schema_validation_failed`, `network_error`, `endpoint_not_allowed`, `server_error`, `bad_request`, `database_error`, `unknown`.
- Keys are redacted from error detail (`sk-…`, `Bearer …`, `api_key=…`). This is covered by a test, and the saved results were scanned: 0 hits.

## 3. Modified files

**New**
- `src/pyxon_parser/llm_client.py`: client, error taxonomy, usage/cost tracking, health check.
- `src/pyxon_parser/document_analysis.py`: hierarchical analysis and evidence grounding.
- `src/pyxon_parser/rag_benchmark.py`: datasets, preflight, metrics, CLI.
- `benchmarks/datasets/*.json`: 8 datasets, 79 items.
- `benchmarks/corpus/heldout_*.txt`: 6 documents.
- `benchmarks/results/*.json`: raw outputs.
- Tests: `tests/test_rag_benchmark.py`, `tests/test_llm_client.py`, `tests/test_ingestion_stages.py`, `tests/test_live_provider.py`, `tests/conftest.py`.

**Modified**
- `app.py`:
  - stage statuses, the semantic-failure message and a re-analysis button;
  - error expander, usage panel and env-based defaults;
  - new benchmark tab and translated enums.
- `src/pyxon_parser/pipeline.py`:
  - explicit stages and `IngestionError`;
  - semantic analysis after indexing and never fatal;
  - analysis cache, document-wide answers and SQL/vector validation.
- `src/pyxon_parser/semantic.py`, `intents.py`, `models.py`, `storage.py`, `pyproject.toml` (`live` marker), `tests/test_semantic.py`.

**Not changed:** extraction, OCR, Arabic normalisation and chunking code. `benchmark.py` (legacy) is kept for its existing tests but is no longer used by the UI.

## 4. Document-wide semantic analysis: live examples

The pipeline works in four steps:
1. Sections are built from the stored chunks. Publisher and front matter are excluded, sections are closed at chunk boundaries, and nothing is truncated.
2. Each section is analysed in parallel.
3. The section results are merged recursively.
4. Every concept, entity and topic must be grounded in a source quote, or it is dropped and counted.

Results are cached by sha256 + pipeline version + model + endpoint + prompt version + section size + context size. Local results are never served as the model's analysis, and the UI's «إعادة التحليل الدلالي» button re-runs the analysis without re-parsing.

| Document | Status | Sections / coverage | Requests | Tokens in / out | Wall time |
|---|---|---|---|---|---|
| غِزْلانُ الغَابَةِ (66 pp.) | complete | 6 / 100% | 7 | 64,931 / 12,927 | 38.1 s |
| الْمَلِكُ النَّجَّارُ (26 pp.) | complete | 2 / 100% | 3 | 17,415 / 4,876 (14,592 cached) | — |
| الْأَرْنَبُ الذَكِيُّ (14 pp.) | partial | 1 / 100% | 2 | 6,959 / 2,353 | — |

- **Gazelles:**
  - central idea: «تدور القصة حول صبر الشقراء ووفائها في مواجهة الخداع والسحر والضياع، حتى تنكشف الحقيقة…»;
  - entities include حبّ الرمان, لؤلؤة, الشقراء, شرهان;
  - support: summary 4/5, central idea 2/2.
- **King:**
  - 10 grounded concepts, e.g. «حب الوطن والواجب الوطني», «التنكر والتعلم العملي»;
  - support: summary 5/6.
- **Titles** are now the file title («الْمَلِكُ النَّجَّارُ»), not a section heading. This was confirmed in the live run.
- **"partial" mostly means interpretive wording.** For example, the rabbit book's «الذكاء والحيلة قد يساعدان على النجاة» is correct but shares too few words with the text for the lexical support check (see §9).

## 5. Intent routing: before and after

Calibration set: 44 questions covering MSA, Gulf/Levantine colloquial, English, and 12 "specific" questions that must **not** be routed document-wide. It was used for tuning, so these are calibration numbers, not held-out ones.

| Router | Correct |
|---|---|
| Old router | **25 / 44** |
| New rules only | 40 / 44 |
| New rules + semantic prototypes | **44 / 44** |

Examples, old → new:
- «إيش فكرة الكتاب؟» general_document_qa → central_idea (rule)
- «وش يبي يقول الكاتب؟» → central_idea (semantic prototype)
- «اعطني الزبدة» → document_summary
- «إيش أهم الأفكار؟» → key_concepts
- «What's this book about?» → central_idea (semantic)

«ما فكرة الذئب للانتقام من الأرنب؟» correctly stays *specific*. Rule-routed cases are also unit tests (`tests/test_ingestion_stages.py`).

## 6. Dataset validation (preflight)

- **8 datasets, 79 items.**
  - Development: Arabic literary (24 items, your 4 books) and informational AR/EN (11).
  - Held-out: Arabic scientific (8), educational (7), technical (7), fully vocalised (7), English (8) and mixed AR/EN (7).
- **Each item records:** id, question, language, type, document (sha256 + name), answerable, expected answer, answer keys and evidence quotes with pages.
- **Item types:** factual, causal, entity, relationship, comparison, process, definition, summary, central idea, metadata, and unanswerable (11 items).
- **Relevance is chunk-id independent.** A chunk is relevant if it contains the evidence quote, matched diacritic- and punctuation-insensitively with ≥60% coverage. A test shows the annotations survive re-chunking.
- **Verification:** all items were author-annotated, and every quote is machine-verified by preflight. Nothing is human-verified.

**Preflight results**

| Store | Status | Measurable items | Excluded |
|---|---|---|---|
| Copy of your live DB | partial | 35/79 | 44 `dataset_mismatch`: the 6 held-out docs are not uploaded. Vector checks were `unverified` because your app holds the Qdrant lock. |
| Isolated store (corpus + your PDFs re-ingested from stored bytes) | valid | 79/79 | — |

Only **15** items can be scored for retrieval ranking. 43 items are in **single-chunk documents**, where every retriever trivially scores 1.0, so they are excluded and not averaged in. 21 items are document-wide or unanswerable.

## 7. Corrected benchmark results (isolated store)

**Answers** (`answers_isolated_*.json`, chunking auto, hybrid + rerank, top 5):

| Metric | Local extractive | gpt-5.4-mini |
|---|---|---|
| Answer correctness (n=65) | 0.615 | **0.954** |
| Grounded correctness | 0.600 | 0.831 |
| Citation accuracy | 0.944 (n=48) | 0.914 (n=58) |
| Citation completeness | 0.948 (n=48) | 0.957 (n=58) |
| Claim-level groundedness | 0.980 (n=45) | 0.851 (n=65) |
| Unanswerable detected (n=11) | 0.909 | **1.000** |
| Development split correctness | 0.741 (n=27) | 0.926 (n=27) |
| Held-out split correctness | **0.526** (n=38) | 0.974 (n=38) |
| Answer latency p50 / p95 | 89 / 337 ms | 1,358 / 15,390 ms |

- **Local mode:**
  - It drops from 0.741 (dev) to 0.526 (held-out). That is the overfitting signal the earlier 0.75 figure hid.
  - Central-idea questions score 0/4 by design: it returns `capability_unavailable` instead of inventing an answer.
- **Generative held-out is not "better than dev"** in any meaningful way: the held-out documents are short (one chunk each) and easy. Read held-out mainly as a regression check across languages and domains.

## 8. Strategy comparison (retrieval, 15 multi-chunk items, top 10)

| Chunking | Strategy | Hit@1 | Hit@3 | Hit@5 | Hit@10 | P@5 | R@5 | R@10 | MRR | nDCG@10 | Latency |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed | dense | 0.067 | 0.467 | 0.600 | 0.667 | 0.200 | 0.567 | 0.589 | 0.295 | 0.384 | 32 ms |
| fixed | sparse | 0.267 | 0.733 | 0.867 | 0.933 | 0.227 | 0.711 | 0.833 | 0.541 | 0.600 | 30 ms |
| fixed | hybrid | 0.200 | 0.667 | 0.800 | 0.867 | 0.240 | 0.722 | 0.778 | 0.458 | 0.534 | 34 ms |
| fixed | hybrid+rerank | 0.267 | 0.800 | 1.000 | 1.000 | 0.280 | 0.889 | 0.944 | 0.554 | 0.660 | 47 ms |
| dynamic | dense | 0.467 | 0.533 | 0.600 | 0.733 | 0.133 | 0.456 | 0.678 | 0.518 | 0.519 | 33 ms |
| dynamic | sparse | 0.400 | 0.733 | 0.867 | 0.933 | 0.187 | 0.711 | 0.911 | 0.584 | 0.631 | 32 ms |
| dynamic | hybrid | 0.267 | 0.733 | 0.867 | 0.933 | 0.187 | 0.711 | 0.911 | 0.526 | 0.587 | 33 ms |
| dynamic | **hybrid+rerank** | **0.467** | **0.867** | **1.000** | **1.000** | 0.227 | 0.878 | **0.978** | **0.663** | **0.709** | 47 ms |

- `auto` chose dynamic for all four books and gave identical numbers.
- **Conclusions:**
  - hybrid + rerank is best under both chunkings;
  - dense alone is weakest on these vocalised literary texts, which is consistent with the 128-token embedding limit (§12);
  - plain hybrid trails sparse on Hit@1 without the reranker.
- **Fairness caveat:** the two chunkings produce different chunk counts per book (fixed 8/22/75/133, dynamic 12/24/94/159). Precision is therefore not directly comparable, and n=15 is small.

## 9. Grounding and citation evaluation (generative run)

Failure classes: 67 ok, 8 `citation_failure`, 3 `answer_generation_failure`, 1 `retrieval_failure`.

**Most citation failures come from the evaluator, not the answers.** The claim check is *lexical*: a claim counts as supported if ≥50% of its content words appear in the cited text. That under-scores two kinds of correct answer:
- **interpretive answers:** four central-idea answers score groundedness 0.0 although all four are correct;
- **cross-language answers:** `mix_after` is an English answer over Arabic evidence, and `mix_relationship` is the reverse.

`rabbit_who` cites chunks that support the answer but are not the annotated ones, which may mean the annotation is incomplete. **A semantic or NLI judge is needed** before these numbers can rank models.

**Real failures**
- `en_summary`: an English question got an **Arabic** summary, because the Arabic-language prompts made the model write every analysis in Arabic. **Fixed after the run** (see §12, item 3): re-run live, the question is answered in English and passes its answer keys.
- `rabbit_summary`: misses the ending (الشوك).
- `water_relationship`: omits the weekly-reports half of the relationship.
- `gazelles_remarriage`: hybrid retrieval misses the evidence on p.8 in its top 10, although the final answer is correct.

**Evaluator fixes made during this run, applied to both modes:**
- Answer keys now tolerate clitics, so «ولا» matches «لا» and «بالذكاء» matches «الذكاء».
- Exactly one result changed: `tech_mysql` (local) went from wrong to right, because the answer «ولا تدعم المنصة MySQL» is correct.
- Both saved runs were **re-scored offline with no new model calls**; the change is recorded in each file's `rescored` field.
- No answer keys were edited after seeing outputs.

## 10. Cost and latency

| Run | Requests (failed) | Prompt tokens (cached) | Completion tokens | Summed request latency |
|---|---|---|---|---|
| Full generative benchmark (79 items + 6 document analyses) | 82 (0) | 119,199 (14,592) | 20,136 | 220.1 s (elapsed 219.2 s) |
| Breakdown: grounded answers | 69 | 87,584 | 4,000 | 110.6 s |
| Breakdown: section analysis | 7 | 23,191 | 8,329 | 59.0 s |
| Breakdown: document merge | 6 | 8,424 | 7,807 | 50.5 s |
| Gazelles 66-page analysis | 7 (0) | 64,931 | 12,927 | 85.0 s (38.1 s wall, 3 in parallel) |

- **Estimated cost: N/A.** No prices are configured, and the code never guesses a price.
- To get USD figures, set `SEMANTIC_PRICE_INPUT_PER_1M`, `SEMANTIC_PRICE_OUTPUT_PER_1M` and optionally `SEMANTIC_PRICE_CACHED_INPUT_PER_1M` from your provider's current price sheet.
- The sidebar panel «استهلاك النموذج في هذه الجلسة» then shows cost; the formula is in `llm_client.estimate_cost`.
- Analyses are cached, so a document's analysis is paid once per model/prompt/config, and global questions after that cost **0 requests** (verified in the browser: «إيش فكرة الكتاب؟» answered from cache).

## 11. Test results

- `pytest`: **161 passed, 3 skipped** (including 2 tests for the output-language fix).
  - 2 skips are the live tests, which are skipped by default.
  - 1 is a pre-existing skip that needs `PYXON_ARABIC_BOOKS`.
- **Live** (`RUN_LIVE_TESTS=1 pytest tests/test_live_provider.py`): **2 passed** against `gpt-5.4-mini`: the health check, and a grounded hierarchical analysis.
- **Mocked**, with no network:
  - error taxonomy for 401, 403, 404, 429 quota vs rate, 400 unsupported parameter with drop and retry, context length, 5xx, timeout, network error, malformed or non-JSON output, truncated output;
  - key redaction, usage per operation, and cost N/A without prices;
  - ingestion stages: a semantic failure keeps the document indexed, a required-stage failure raises `IngestionError` with every stage status, and retry uses stored chunks without re-parsing;
  - cache hit/miss and cache-key invalidation, and no reuse of local results;
  - document-wide routing, diacritic preservation and SQL/vector consistency;
  - metrics: no relevant chunks gives N/A, multiple relevant chunks, duplicate ids, misses, any/all keys, clitics, unanswerable;
  - preflight `invalid`, `partial`, `stale_annotation`, `missing_annotation` and `index_inconsistent`, plus annotations that survive re-chunking.
- `ruff check` and `ruff format --check`: clean.
- **Browser:** the app was run on the isolated store in the built-in browser pane, covering load, chat and the benchmark tab, with **0 console messages**. The upload flow was not exercised in the browser, because the pane cannot attach files; it is covered by tests.

## 12. Limitations

1. **Held-out data is weak.** The held-out documents were written during this task by the same author as the system. They are short (one chunk each), so they test answering, not ranking. Retrieval conclusions rest on **15 items from 4 development books**.
2. **Grounding is lexical.** It under-rates interpretive and cross-language claims (§9) and needs an NLI or LLM judge.
3. **Analysis language: fixed.** The analysis now follows the document's language: English when Arabic letters are under 20% of the text, otherwise Arabic, so mixed AR/EN documents stay Arabic. Live on `heldout_en_policy.txt` the analysis came back in English, status changed from partial to complete, and summary support rose from 0/6 to 0.67 (2 requests, 1,603 / 2,071 tokens). The tables in §7–§10 were measured **before** this fix. The prompt version is now `hierarchical-analysis-2-output-language`, so cached analyses are recomputed once per document on first use. Remaining gap: an English question about an Arabic document still gets an Arabic answer.
4. **Embedding truncation.** The embedding model truncates at 128 tokens, while chunks are longer. This likely explains the weak dense-only results.
5. **Retrieval miss.** `gazelles_remarriage`: hybrid retrieval misses the evidence on p.8 in its top 10.
6. **Remote Qdrant.** The `QDRANT_URL` in `.env` returns 403 (§2), so a restart of your app with that variable set will break vector search.
7. **Contradictory status.** The specific exception behind the original double message could not be recovered, because the old code did not log it. The code path is now structurally impossible, and failures are logged.
8. **Running app untouched.** Your running Streamlit app (terminal tab 0) was not restarted. It may pick up `app.py` edits on its next rerun, but restart it to be sure the new modules are loaded. Your live `data/` store was only read through a copy, never written.
