# Performance, memory and scalability report (2026-12-01, run prefix `2026-12-01_r3`)

This report complements [PERFORMANCE_OPTIMIZATION_REPORT.md](PERFORMANCE_OPTIMIZATION_REPORT.md),
which covers the optimization work: semantic-analysis parallelism, caching and vector reuse. This
report gives the final measured figures with repeats.

Raw data:
- `benchmarks/results/2026-12-01_r3_performance_repeats.json` (`scripts/perf_repeats.py`);
- `benchmarks/results/2026-12-01_r3_scale_vectors.json` (`python -m pyxon_parser.scale_benchmark`).

## 1. Environment

| Item | Value |
|---|---|
| CPU | Intel64 Family 6 Model 165 (Comet Lake, i7-10750H class), 6 cores / 12 threads, CPU only |
| RAM | 15.9 GB |
| OS / Python | Windows 11 (build 26300), Python 3.11.15 |
| Embedding model | `paraphrase-multilingual-MiniLM-L12-v2` (384-d), local |
| Stores | Fresh temporary SQLite + embedded Qdrant per run. The application databases and Qdrant Cloud are never opened |
| Semantic LLM stage | Disabled in these runs (`run_semantic=False`). Its cost is measured separately (section 5) |

## 2. Method

- **Repeats:** 5 per workload. Each repeat runs in a **fresh Python process**.
- **Cold:** importing the stack, loading the embedding model, then ingesting into an empty store.
- **Warm:** the same files are ingested again in the same process into a second empty store. The
  model is loaded, nothing is cached in the stores, and the semantic cache is not involved.
- **Retrieval readiness:** the wall-clock time of `ingest()`, from monotonic `perf_counter` stage
  timings. After it returns, the document is searchable.
- **RSS:** measured with `psutil` at start, after imports and after model load. The peak during
  the cold ingest is sampled every 50 ms.
- **Query latency:** 20 hybrid + rerank queries (Arabic and English) per repeat on the warm store,
  so 100 samples per workload.
- **Statistics:** with n = 5, p95 equals the maximum; it is reported for completeness. Windows
  trims working sets between steps, so the *peak* RSS is the reliable memory figure.

## 3. Ingestion: time to retrieval readiness

| Workload | Files | Size | Chunks | Cold ready, median (min–max) | Warm ready, median (min–max) |
|---|---|---:|---:|---:|---:|
| Small | 1 English TXT | 1.2 KB | 1 | 0.15 s (0.14–0.25) | 0.15 s (0.11–0.18) |
| Medium | 26-page vocalized Arabic PDF | 6.0 MB | 24 | 3.59 s (3.00–4.21) | 2.84 s (2.58–3.79) |
| Large | 100-page vocalized Arabic PDF | 5.8 MB | 156 | 17.6 s (16.7–30.2) | 15.5 s (14.5–22.3) |
| Multiple documents | 11 files (6 TXT, 3 DOCX, 2 PDF) | 0.4 MB | 13 | 2.81 s (2.52–3.00) | 1.69 s (1.53–1.97) |

**Fixed costs per process (all workloads, 20 repeats):**
- Importing the stack: 2.2–3.6 s.
- Loading the embedding model: median 20.4–24.1 s, range 19.6–27.7 s.

Both are paid once per server process, not per document.

**Where the time goes** (warm, median ms):

| Workload | Extraction | Structure | Chunking | SQL | Vector indexing (embedding + Qdrant) |
|---|---:|---:|---:|---:|---:|
| Medium (26 pp) | 762 | 554 | 26 | 79 | 1,192 |
| Large (100 pp) | 4,970 | 1,561 | 121 | 145 | 7,365 |
| Multiple (11 files) | 196 | 202 | 12 | 157 | 996 |

Embedding dominates, followed by PDF glyph-layout extraction. Repeat 2 of the large book was slow
in both phases (cold 30.2 s, warm 22.3 s), which points to machine noise rather than a cold-start
effect. The other four cold repeats are 16.7–18.0 s.

## 4. Memory

| Workload | RSS after imports | RSS after model load | Peak during cold ingest |
|---|---:|---:|---:|
| Small | 91 MB | 1,210 MB | 1,216 MB |
| Medium | 94 MB | 1,211 MB | 1,350 MB (max 1,352) |
| Large | 94 MB | 1,211 MB | 1,379 MB (max 1,424) |
| Multiple | 94 MB | 1,212 MB | 1,257 MB |

The embedding model accounts for about 1.1 GB. Indexing a 100-page book adds at most about
210 MB. A deployment therefore needs **≥ 2 GB RAM**; `render.yaml` uses the 2 GB plan.

## 5. Semantic analysis (LLM stage, separate from readiness)

This stage is measured in [PERFORMANCE_OPTIMIZATION_REPORT.md](PERFORMANCE_OPTIMIZATION_REPORT.md)
on the 66-page book with `gpt-5.4-mini`:

- **Duration:** 25.7 s with 6 parallel section requests, versus 86.6 s sequentially.
- **Re-opening an analysed document:** 3.9–4.0 s with 0 requests (cache hit).
- **UI timing:** the UI shows this stage's time separately from retrieval readiness. On the
  2-page sample it showed: ready 0.5 s, semantic 16.0 s, total 16.4 s. A second open showed a cache
  hit with 0 requests.

## 6. Retrieval latency and scalability

**Query latency on the workload stores** (hybrid + rerank, 100 queries each):

| Store | p50 | p95 | Max |
|---|---:|---:|---:|
| 1 chunk | 41 ms | 73 ms | 127 ms |
| 13 chunks (11 docs) | 43 ms | 57 ms | 89 ms |
| 24 chunks | 61 ms | 98 ms | 118 ms |
| 156 chunks | 57 ms | 79 ms | 139 ms |

**Growth to about 4,000 vectors** (one run; per step, 20+ queries per mode):

| Step | Vectors | Ingest throughput | Dense p95 | Sparse p95 | Hybrid + rerank p50 / p95 | SQLite | Qdrant |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 document | 1 | 6 chunks/s | 66 ms | 67 ms | 41 / 57 ms | 0.07 MB | 0.01 MB |
| Samples + corpus | 19 | 6 chunks/s | 47 ms | 38 ms | 41 / 45 ms | 0.75 MB | 0.09 MB |
| Growth | 981 | 15.7 chunks/s | 57 ms | 37 ms | 55 / 63 ms | 7.2 MB | 3.9 MB |
| Growth | 1,968 | 15.7 chunks/s | 52 ms | 64 ms | 62 / 81 ms | 13.8 MB | 7.9 MB |
| Growth | 3,940 | 17.1 chunks/s | 56 ms | 65 ms | 71 / 80 ms | 27.0 MB | 15.8 MB |

**At the final size:**
- Reopening the store with 3,940 vectors takes 0.54 s.
- Model load in this run: 27.0 s.
- RSS was 1,210 MB after model load and peaked at 1,354 MB during growth. Later per-step RSS
  readings are lower because Windows trimmed the working set; they are not real reductions.

**Interpretation:**
- Hybrid + rerank latency grows sub-linearly: p50 41 → 71 ms from 1 to 3,940 vectors. Dense search
  stays flat (embedded Qdrant).
- The growth comes mostly from the rerank over more candidates and from FTS5.
- Ingestion is embedding-bound, at about 16–17 chunks/s on this CPU.
- The synthetic growth documents are sentence samples of the corpus. They measure scale behaviour,
  not answer quality.

## 7. Limits and recommendations

- **Scope:** single-user, single process, CPU only. Concurrency was not load-tested.
- **Larger corpora:** beyond tens of thousands of chunks, use Qdrant Cloud or a server (already
  supported via `QDRANT_URL`) and PostgreSQL behind the SQL store interface. Ingestion should then
  move to a background queue: about 1 s per 16 chunks blocks the Streamlit script thread.
- **Cold start:** the 20–27 s model load is paid at process start. The Docker image bakes the model
  in, avoiding the download but not the load.

## 8. Reproduce

```bash
python scripts/perf_repeats.py benchmarks/results/<run-id>_performance_repeats.json --repeats 5 \
    --workload small=benchmarks/corpus/heldout_en_policy.txt \
    --workload medium=<26-page.pdf> --workload large=<100-page.pdf> \
    --workload "multi=benchmarks/corpus/*.txt,samples/*.docx,samples/*.pdf"
python -m pyxon_parser.scale_benchmark --output benchmarks/results/<run-id>_scale_vectors.json \
    --targets 1000,2000,4000
```

The medium and large workloads used two of the Hindawi development books. They are not
redistributed; any 25–100-page PDF reproduces the shape of the measurement.
