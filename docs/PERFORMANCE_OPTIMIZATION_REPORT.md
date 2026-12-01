# Performance optimization report — 2026-12-01

Every number here was measured on this machine (Windows 11, CPU only) against the real
configured model (`gpt-5.4-mini` through the OpenAI-compatible endpoint in `.env`). Measurements
used an isolated temporary SQLite and embedded Qdrant store, so the live databases were not
touched. No key, document text or prompt content is written to any result file.

- Test document: `gazelles.pdf` (غزلان الغابة, 66 pages, 88,142 characters of content, 87 chunks).
  It is not committed, for copyright reasons.
- Raw results are in `benchmarks/performance/`.
- Measurement scripts are in `benchmarks/performance/scripts/`.

## 1. Where the time went (baseline)

`profile_ingest.py`, default settings before the changes
(`baseline_profile.json`):

| Stage | Time |
|---|---:|
| Extraction (glyph-layout PDF engine) | 4.56 s |
| Structure analysis | 0.82 s |
| Chunking | 0.07 s |
| SQL storage | 0.12 s |
| Vector indexing (embedding + Qdrant upsert) | 4.12 s |
| **Semantic analysis (model)** | **38.72 s** |
| **Total ingestion** | **49.33 s** |

Semantic analysis was 78% of the total. It sends one request per 16,000-character section
(6 sections here) and then one `document_merge` request. Each request takes 10–16 s:

- 30 section requests across the sweep: median 12.1 s, p90 13.9 s, max 15.8 s.
- 5 merge requests: median 12.5 s.

Section requests return about 2,000 completion tokens. Latency is dominated by output
generation, at a median of about 162 tokens/s. So request count and concurrency matter more
than prompt size.

**Re-opening the same file repeated the whole analysis.** Two re-ingestions of the identical
bytes took 65.8 s and 47.0 s and sent 7 model requests each.

The cause: the document id is derived from the content hash, so a re-ingest replaces the
`documents` row. `DELETE FROM documents` cascaded to `semantic_analyses`, so the cached analysis
was deleted every time.

Vectors were also recomputed on every re-ingest: 87 chunks embedded again, all points deleted
and re-upserted.

## 2. Request profile per analysis

| Purpose | Requests | Prompt tokens | Completion tokens | Latency (each) | Concurrency |
|---|---:|---:|---:|---:|---|
| `section_analysis` | 6 | 7.6k–10.4k each | 1.6k–2.1k each | 10–16 s | parallel (bounded pool) |
| `document_merge` | 1 | 7.8k | 2.1k | 12–14 s | after all sections |
| **Total** | **7** | **≈65.5k** | **≈14k** | | |

Additional details:

- **Retries:** 0 on these runs (no errors).
- **Provider-side prompt caching:** 56,832 of about 65.5k prompt tokens were reported as cached on
  repeated sweeps of the same document. A first-ever analysis of a new document gets less.
- **Cost:** no price list was verified for this model, so no monetary figure is given. Cost is the
  token counts above times the provider's prices.

## 3. Changes

### 3.1 Bounded parallelism: default 3 → 6 workers (hard cap 8)

`sweep_semantic.py`: the same 87 chunks, the same model, run once per setting
(`semantic_sweep.json`):

| Workers | Wall time | Prompt / completion tokens | Status |
|---:|---:|---:|---|
| 1 | 86.6 s | 65,196 / 13,766 | complete |
| 2 | 47.2 s | 65,251 / 13,402 | complete |
| 3 (old default) | 39.7 s | 65,477 / 14,548 | partial¹ |
| 4 | 39.6 s | 65,244 / 13,445 | complete |
| **6 (new default)** | **26.7 s** | 65,407 / 13,437 | complete |

¹ "partial" means one model-written central-idea claim was rejected by evidence grounding. That
is run-to-run model variation, not an effect of concurrency: the 1-worker and 6-worker runs had
all claims supported.

- **Why 6 is faster:** with 6 sections, 3 or 4 workers need two waves of about 12 s. Six workers need
  one, and the merge then follows.
- **Bounds:** `SEMANTIC_PARALLEL_REQUESTS` still configures the setting. It is capped at 8, so one
  document cannot open an unbounded number of provider connections.
- **Order and budgets:** results are collected in submission order, so section order and
  provenance are unchanged. Per-request budgets (demo mode) still apply inside the pool.

### 3.2 Rate limits, timeouts and retries

- **Transient failures** (`rate_limited`, `timeout`, `server_error`, `network_error`,
  `invalid_structured_response`): a section is retried up to 3 attempts.
  - Backoff is exponential with full jitter (`SEMANTIC_BACKOFF_SECONDS`, default 2 s), so
    parallel workers do not retry in lockstep.
  - A provider `Retry-After` header (in seconds, capped at 60) is honoured as the minimum wait.
- **Permanent failures** are never retried: invalid key, permission, quota, budget, bad request
  and context too long.
- **Timeouts** are unchanged: `SEMANTIC_TIMEOUT_SECONDS` per request.
- **Tests** (in `tests/test_performance_cache.py`):
  - bounded peak concurrency with order preserved;
  - one 429 then success gives 2 attempts;
  - 401 gives 1 attempt;
  - `Retry-After` is honoured.

### 3.3 Reasoning effort: checked, not adopted

With `reasoning_effort=low` (`semantic_effort.json`):

- **The provider rejected `temperature=0.1`** for every request when the parameter was set. The
  client dropped the parameter and retried, which cost 6 extra failed round trips.
- **Slower:** wall time was 32.4 s versus 26.7 s.
- **Extra tokens:** 246 reasoning tokens were added.

Without the parameter the model reported 0 reasoning tokens. The parameter is therefore not sent.
Only parameters verified by these runs are used.

### 3.4 Analysis cache survives re-ingestion and restarts

- **Re-save preserves analyses:** `SQLStore.save` keeps the `semantic_analyses` rows of the
  previous version of the same content and restores them after the row replacement.
- **Cache hit restores the summary:** on a hit, `DocumentPipeline.document_analysis` also writes
  the cached summary back to the `documents` row.
- **No stale analysis:** the cache key covers:
  - the content hash and extraction pipeline version;
  - model, endpoint and prompt version;
  - section size, context limit and output language;
  - a fingerprint of the stored chunk ids and texts.

  Evidence cites chunk ids, so re-chunking the same file (another strategy or chunk size)
  invalidates the analysis instead of serving evidence for chunks that no longer exist.
- **Refreshing the analysis alone:** `document_analysis(id, force=True)` (the UI's
  «إعادة التحليل الدلالي») re-runs only the model stage. It does not re-parse or re-index.

### 3.5 Vector reuse for unchanged chunks

Before replacing the SQL rows, the pipeline snapshots the stored chunk ids and texts and the
embedding model. Embedding and upsert are skipped when all of these hold:

- the new chunk set is identical (same ids and same texts);
- the embedding model is unchanged;
- Qdrant holds exactly those point ids.

Any doubt (missing points, a changed model, changed chunks, or an error while checking) means a
full re-index. The stage reports `reused_existing_vectors`, and the final validation still
compares SQL and Qdrant counts.

### 3.6 Staged ingestion in the UI

`ingest(..., run_semantic=False)` stores and indexes the document and then stops:

- **Cached analysis:** if a cached analysis exists, it is attached (no request) and the stage
  reports `cache: hit`.
- **Otherwise:** the stage reports `deferred`.

The app now runs this in two visible steps:

1. «تم استخراج المستند وفهرسته، وأصبح جاهزًا للبحث.» The document is searchable at this point.
2. A separate «جارٍ التحليل الدلالي…» status runs `document_analysis`. A failure is reported on
   that stage and never un-indexes the document.

Both steps run in the Streamlit script thread. Only the HTTP calls of the section requests use
worker threads, and those never touch Streamlit elements.

## 4. Results after the changes

`after_profile.json`, same file, same model, same isolated setup:

| | Before | After |
|---|---:|---:|
| First ingestion, total | 49.33 s | **34.57 s** |
| — semantic analysis stage | 38.72 s | **25.72 s** |
| — model requests | 7 | 7 |
| — prompt / completion tokens | ≈65.5k / ≈14.5k | 65,539 / 14,140 |
| Re-opening the same file (2 runs) | 65.8 s, 47.0 s · 7 requests each | **4.04 s, 3.85 s · 0 requests** |
| Embedding time over 3 ingestions | 9.28 s | **3.24 s** (re-opens reuse vectors) |
| Qdrant upsert time over 3 ingestions | 2.43 s | **0.90 s** |
| Analysis outcome | complete, 10 concepts / 12 entities / 6 topics | complete, 10 / 12 / 6, coverage 1.0, central idea 2/2 supported |

Extraction differs between the two runs (4.56 s versus 3.14 s). That stage was not changed, so
the difference is run-to-run variance on this machine.

**Memory.** End-of-run process RSS is not a reliable before/after metric on this host. Two
identical model-free runs of the current code reported 1,188 MB and 878 MB, and the profiles
reported 606 MB before and 1,380 MB after while other benchmarks ran concurrently. None of the
changes touch the embedding model or the vector path, which dominate memory. The isolated peak
measurement in `benchmarks/scale_results.json` (1,362 MB at 1,968 vectors) remains the reference.

## 5. Retrieval quality is preserved

Same command as the earlier same-day run:
`python -m pyxon_parser.rag_benchmark --mode isolated --chunking fixed,dynamic,auto --no-answers --local`
(`benchmarks/performance/retrieval_after_optimization.json`). The before figures are
`benchmarks/audit_2026-12-01/evidence/retrieval_rerun_metrics.json`. Ranked items: n = 15.

| Chunking · strategy | Hit@1 | Hit@5 | R@5 | MRR | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| dynamic · hybrid+rerank (default) | 0.467 → 0.467 | 1.000 → 1.000 | 0.878 → 0.878 | 0.663 → 0.658 | 0.710 → 0.715 |
| dynamic · hybrid | 0.267 → 0.333 | 0.867 → 0.867 | 0.711 → 0.744 | 0.526 → 0.549 | 0.587 → 0.607 |
| dynamic · sparse | 0.400 → 0.467 | 0.867 → 0.867 | 0.711 → 0.744 | 0.584 → 0.624 | 0.631 → 0.680 |
| dynamic · dense | 0.467 → 0.467 | 0.600 → 0.667 | 0.456 → 0.556 | 0.518 → 0.526 | 0.519 → 0.526 |
| fixed · hybrid+rerank | 0.267 → 0.267 | 1.000 → 1.000 | 0.889 → 0.889 | 0.554 → 0.554 | 0.660 → 0.660 |
| fixed · hybrid | 0.200 → 0.133 | 0.800 → 0.800 | 0.722 → 0.722 | 0.456 → 0.420 | 0.533 → 0.509 |

**Attribution.** This optimization changed no retrieval code and no indexed text:

- all 179 pages of the four benchmark books extract byte-identically with the old and new PDF
  line grouping;
- the only PDFs whose text changed are the two copies of the vocalized test document (see
  `docs/ARABIC_HARAKAT_COMPLIANCE.md`).

The one-item movements above are therefore attributable to remediation work done earlier the same
day, between the two runs. With n = 15, one item is 0.067 Hit@1.

Reranking stays enabled by default. Per-query latency figures (35–85 ms) varied with concurrent
load on the machine and are not compared.

## 6. Evaluation coverage

The ranking metrics above cover only n = 15 of 79 items. Exclusion is deliberate:

- 43 items are in documents that form a single chunk, where any retriever trivially ranks the
  only chunk first;
- 21 items are document-wide or unanswerable, with no gold chunk.

Scoring them would inflate the result. To widen coverage honestly, the following labelled
supplementary runs re-chunk the same corpus small enough that short documents span several chunks:

- `benchmarks/performance/retrieval_coverage_small_chunks.json`, with `CHUNK_TARGET_CHARS=400`;
- the harakat benchmark, which uses 220-character chunks and excludes documents with fewer than
  3 chunks.

These runs are reported separately and are never mixed into the main table.

## 7. Not changed, and why

- **Embedding model and database architecture:** unchanged. No measurement justified a change.
- **Prompt texts and output schema:** unchanged. Latency comes from output tokens, but trimming
  the requested fields would change analysis content and needs a quality evaluation first.
- **The merge request:** kept. It produces the document-level central idea, summary and
  de-duplicated concepts, and one request (about 12 s) is the minimum for that.

## 8. Reproduce

```bash
# per-stage and per-request profile; --repeat-open re-ingests the same bytes twice
python benchmarks/performance/scripts/profile_ingest.py <book.pdf> out.json label --repeat-open
# parallelism / reasoning-effort sweep on fixed chunks
python benchmarks/performance/scripts/sweep_semantic.py <book.pdf> out.json p=1 p=3 p=6 p=6,effort=low
# retrieval quality
python -m pyxon_parser.rag_benchmark --mode isolated --chunking fixed,dynamic,auto --no-answers --local
```

The profile and sweep scripts send real model requests (about 7 per analysis) when a model is
configured.
