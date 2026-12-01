# Benchmark report — final round (2026-12-01, run prefix `2026-12-01_r3`)

Every number in this report was produced in this round by the commands in section 7. Raw outputs
are in `benchmarks/results/` under the `2026-12-01_r3_*` prefix. Earlier results are kept beside
them unchanged and are cited as "before". The dataset annotations were not edited.

## 1. Corpus, datasets and preflight

| Dataset | Split | Items | Documents | Language |
|---|---|---:|---|---|
| `dev_arabic_literary` | development | 24 | 4 Hindawi children's books (vocalized Arabic PDFs, 14–100 pages) | ar, ar-colloquial |
| `dev_informational_ar_en` | development | 11 | 2 short informational texts | ar, en |
| `heldout_ar_educational` | held-out | 7 | 1 TXT fixture | ar |
| `heldout_ar_scientific` | held-out | 8 | 1 TXT fixture | ar |
| `heldout_ar_technical` | held-out | 7 | 1 TXT fixture | ar |
| `heldout_ar_vocalized` | held-out | 7 | 1 fully vocalized TXT fixture | ar |
| `heldout_en_policy` | held-out | 8 | 1 TXT fixture | en |
| `heldout_mixed_ar_en` | held-out | 7 | 1 mixed Arabic–English TXT fixture | ar/en |
| **Total** | | **79** | 12 documents | |

**Preflight before this round** (export from the live UI): status *partial*, with 35 of 79 items
valid, 15 ranking-evaluable and 44 dataset-mismatch exclusions.

**Root cause:** the six `heldout_*.txt` fixtures were never ingested into the live index. The
mismatch was in the index, not the dataset.

**This round:** the benchmark runs in `--mode isolated`. That mode ingests all 12 documents into a
fresh temporary SQLite + embedded Qdrant store: the held-out fixtures from `benchmarks/corpus`, and
the four books by sha256 from the application database, read-only. The live database and Qdrant
Cloud are not touched.

| Chunk size | Preflight | Valid items | Ranking-evaluable | Excluded from ranking |
|---|---|---:|---:|---|
| 1,400 chars (production default) | valid | 79 / 79 | 15 | 43 single-chunk documents, 21 without evidence annotation (summaries, metadata, unanswerable) |
| 400 chars (ranking sensitivity) | valid (dynamic, auto), partial (fixed: 1 evidence quote crosses a chunk boundary) | 79 / 79 (fixed: 78) | 57–58 | 21 without evidence annotation |

At the production chunk size each held-out fixture fits in one chunk. Ranking is then trivially
perfect and excluded, so the 1,400-char ranking metrics cover only the four literary books
(n = 15). The 400-char run makes all 12 documents multi-chunk. It measures ranking quality over 58
items, including the held-out English and Arabic sets. It is a measurement configuration, not the
deployed one.

## 2. Retrieval (Precision, Recall, Hit rate, MRR, nDCG, latency)

Mean over ranking-evaluable items; latency is the mean per query on CPU.

### 2.1 Production chunk size (1,400 chars), n = 15 (development literary set only)

| Strategy | Mode | P@1 | P@3 | R@3 | R@5 | R@10 | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR | nDCG@5 | nDCG@10 | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed | dense | 0.067 | 0.244 | 0.389 | 0.567 | 0.589 | 0.067 | 0.467 | 0.600 | 0.667 | 0.295 | 0.374 | 0.384 | 46 |
| fixed | sparse | 0.333 | 0.289 | 0.556 | 0.756 | 0.878 | 0.333 | 0.733 | 0.867 | 0.933 | 0.563 | 0.589 | 0.637 | 59 |
| fixed | hybrid | 0.133 | 0.289 | 0.478 | 0.722 | 0.778 | 0.133 | 0.600 | 0.800 | 0.867 | 0.419 | 0.486 | 0.509 | 70 |
| fixed | hybrid + rerank | 0.267 | 0.311 | 0.622 | 0.889 | 0.944 | 0.267 | 0.800 | 1.000 | 1.000 | 0.554 | 0.637 | 0.660 | 75 |
| dynamic | dense | 0.467 | 0.178 | 0.433 | 0.556 | 0.678 | 0.467 | 0.533 | 0.667 | 0.733 | 0.526 | 0.481 | 0.526 | 36 |
| dynamic | sparse | 0.467 | 0.244 | 0.544 | 0.744 | 0.978 | 0.467 | 0.667 | 0.867 | 1.000 | 0.624 | 0.593 | 0.680 | 37 |
| dynamic | hybrid | 0.333 | 0.244 | 0.589 | 0.744 | 0.911 | 0.333 | 0.733 | 0.867 | 0.933 | 0.548 | 0.546 | 0.607 | 36 |
| dynamic | **hybrid + rerank** | **0.467** | 0.267 | **0.656** | 0.878 | **0.978** | **0.467** | 0.800 | **1.000** | **1.000** | **0.658** | **0.675** | **0.715** | 54 |
| auto | hybrid + rerank | 0.467 | 0.267 | 0.656 | 0.878 | 0.978 | 0.467 | 0.800 | 1.000 | 1.000 | 0.658 | 0.675 | 0.715 | 58 |

`auto` picks dynamic for all four books, so its rows equal the dynamic rows. These values
reproduce the previous round exactly (hybrid+rerank dynamic MRR 0.658, nDCG@10 0.715).

### 2.2 400-char chunks, n = 57–58 (all 12 documents, development + held-out)

| Strategy | Mode | P@1 | R@3 | R@5 | R@10 | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR | nDCG@5 | nDCG@10 | ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed | dense | 0.526 | 0.746 | 0.778 | 0.813 | 0.526 | 0.754 | 0.789 | 0.842 | 0.640 | 0.666 | 0.679 | 67 |
| fixed | sparse | 0.632 | 0.760 | 0.792 | 0.833 | 0.632 | 0.807 | 0.842 | 0.877 | 0.721 | 0.714 | 0.730 | 71 |
| fixed | hybrid | 0.684 | 0.795 | 0.857 | 0.906 | 0.684 | 0.842 | 0.877 | 0.947 | 0.775 | 0.774 | 0.793 | 71 |
| fixed | hybrid + rerank | 0.719 | 0.830 | 0.866 | 0.912 | 0.719 | 0.860 | 0.877 | 0.947 | 0.800 | 0.800 | 0.818 | 73 |
| dynamic / auto | dense | 0.517 | 0.750 | 0.764 | 0.782 | 0.517 | 0.759 | 0.776 | 0.810 | 0.630 | 0.656 | 0.663 | 56–66 |
| dynamic / auto | sparse | 0.655 | 0.773 | 0.787 | 0.836 | 0.655 | 0.828 | 0.828 | 0.897 | 0.743 | 0.724 | 0.745 | 54–64 |
| dynamic / auto | hybrid | 0.655 | 0.825 | 0.851 | 0.891 | 0.655 | 0.862 | 0.879 | 0.931 | 0.766 | 0.773 | 0.789 | 55–68 |
| dynamic / auto | **hybrid + rerank** | **0.724** | 0.825 | 0.851 | 0.902 | **0.724** | 0.862 | 0.879 | 0.931 | **0.801** | 0.795 | 0.816 | 59–66 |

At this size, fixed and dynamic are within one item of each other (MRR 0.800 vs 0.801). The
held-out fixtures have no headings, so both strategies produce the same chunks for them. Hybrid +
rerank is the best mode in every configuration.

### 2.3 Breakdown (400 chars, auto, hybrid + rerank)

Source: `2026-12-01_r3_retrieval_400chars_fixed-dynamic-auto_breakdown.json`.

| Group | Items | Ranked | Hit@1 | Hit@5 | MRR | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| **Split:** development | 35 | 24 | 0.542 | 0.708 | 0.630 | 0.642 |
| **Split:** held-out | 44 | 34 | 0.853 | 1.000 | 0.922 | 0.938 |
| **Language:** Arabic | 58 | 43 | 0.721 | 0.837 | 0.778 | 0.786 |
| **Language:** English | 17 | 14 | 0.714 | 1.000 | 0.857 | 0.895 |
| **Language:** Arabic colloquial | 4 | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| **Vocalization:** vocalized documents | 31 | 20 | 0.600 | 0.650 | 0.631 | 0.622 |
| **Vocalization:** plain documents | 48 | 38 | 0.789 | 1.000 | 0.890 | 0.918 |
| **Genre:** Arabic literary (books) | 24 | 15 | 0.467 | 0.533 | 0.509 | 0.501 |
| **Genre:** Arabic fully vocalized (held-out) | 7 | 5 | 1.000 | 1.000 | 1.000 | 0.984 |
| **Genre:** Arabic technical | 7 | 6 | 1.000 | 1.000 | 1.000 | 1.000 |
| **Genre:** Arabic scientific | 8 | 6 | 0.833 | 1.000 | 0.917 | 0.918 |
| **Genre:** Arabic educational | 7 | 5 | 0.800 | 1.000 | 0.867 | 0.914 |
| **Genre:** English policy | 8 | 6 | 0.833 | 1.000 | 0.917 | 0.939 |
| **Genre:** informational AR/EN | 11 | 9 | 0.667 | 1.000 | 0.833 | 0.877 |
| **Genre:** mixed AR/EN | 7 | 6 | 0.667 | 1.000 | 0.833 | 0.877 |
| **Type:** factual | 20 | 20 | 0.900 | 1.000 | 0.950 | 0.953 |
| **Type:** causal | 15 | 15 | 0.533 | 0.800 | 0.665 | 0.698 |
| **Type:** entity | 9 | 9 | 0.667 | 0.778 | 0.705 | 0.707 |
| **Type:** relationship | 5 | 5 | 0.600 | 0.800 | 0.729 | 0.758 |
| **Type:** comparison | 4 | 4 | 0.750 | 1.000 | 0.875 | 0.908 |
| **Type:** process | 3 | 3 | 0.667 | 0.667 | 0.667 | 0.667 |
| **Type:** definition | 2 | 2 | 1.000 | 1.000 | 1.000 | 1.000 |

**Reading the breakdown:**
- The weakest group is the long literary books: 14–100 pages, many near-duplicate narrative
  passages, and questions phrased with synonyms of the source wording.
- "Vocalized" is confounded with that genre: every literary book is vocalized. The fully
  vocalized held-out fixture scores Hit@1 1.000, so vocalization by itself is not the cause.
  Harakat-specific retrieval is measured separately in
  [ARABIC_HARAKAT_COMPLIANCE.md](ARABIC_HARAKAT_COMPLIANCE.md) §4: full, partial and unvocalized
  query forms give identical top-1 results.
- Causal and entity questions are the hardest question types.
- Groups with fewer than 5 ranked items are indicative only.

## 3. Chunking quality

Source: `2026-12-01_r3_chunking_quality.json` (`scripts/chunking_quality.py`). The source is the
production chunker with defaults of 1,400 / 180 / 360 chars. It runs over 18 documents: 4 books,
6 held-out fixtures, and 8 samples across TXT, DOCX, DOC and PDF.

| Check | Result |
|---|---|
| Coverage of non-whitespace block text | **1.000 for all 18 documents, every strategy.** 0 characters lost; running headers and footers are excluded by design and counted separately |
| Provenance | 0 errors: every chunk's `source_spans` matches its pieces, and every span page is in `source_pages` |
| Mid-word boundaries | 0 |
| Chunk ids | unique in every run |
| Automatic selection | books (4–98 headings, length variation 0.92–1.35) → **dynamic**. Uniform held-out texts (0–1 headings, variation 0.39–0.68) → **fixed**. Structured samples with ≥ 2 headings → dynamic |

**Why *غزلان الغابة* went from 94 to 87 chunks.** The cause is the remediation-round-2 rule
"short units merge across sections up to the target size". With that rule disabled, the same
document yields exactly 94 chunks again. The comparison:

| Variant (*غزلان الغابة*, 66 pages) | Chunks | Min chars | Median | Mean | Chunks < 360 | Multi-section chunks | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current (cross-section merge) | 87 | 370 | 1,138 | 1,023 | 0 | 4 | 1.000 |
| Same-section-only merge (old rule) | 94 | 65 | 1,062 | 947 | 10 | 0 | 1.000 |
| Forced fixed | 75 | 390 | 1,231 | 1,191 | 0 | 0 | 1.000 |

The 7 fewer chunks are the 10 sub-minimum fragments (e.g. a 65-char sub-section), now merged into
a neighbour. Word count (10,034) and text pages (56) are unchanged, and no text is lost.

The stored vectors were re-synchronized: the live health check reports 0 missing, orphaned or
stale vectors. Benchmark annotations are not affected, because evidence is matched by quote text
against the current chunks, not by chunk id.

**Fixed vs dynamic under controlled conditions** (same documents, same chunker sizes):
- Dynamic yields smaller, section-aligned chunks on structured books (87 vs 75 chunks; median
  1,138 vs 1,231).
- It is the better retrieval configuration at the production size: MRR 0.658 vs 0.554, Hit@1
  0.467 vs 0.267 (section 2.1).
- At 400 chars the two are equivalent (section 2.2).
- Topic mixing on a 6-topic document (earlier audit, `chunking_selection_and_quality.json`):
  dynamic 0/6 chunks vs fixed 3/6.

## 4. End-to-end RAG evaluation

Three modes were run on the same isolated store (79 items, `--chunking auto`, hybrid + rerank, top 5):

- **A — retrieval only.** No answer is generated; this is section 2.
- **B — local extractive** (`--local`). No model requests; it selects and cites source sentences.
- **C — generative** (`gpt-5.4-mini`, the configured `SEMANTIC_*` provider). It produces a grounded
  answer with validated citations.

**What "before" means.** "Before" is the run at the start of the day
(`answers_isolated_*.json`, 02:09). It predates two sets of changes: the round-2 chunker change
(cross-section merge) and this round's fixes. The before/after deltas therefore cover both, not
this round alone. `2026-12-01_r3a_*` is an intermediate run within this round, after the first
causal fix and before the corrected answer guidance.

### 4.1 Answer quality

| Metric | B before | B after | C before | C intermediate (`r3a`) | **C after** |
|---|---:|---:|---:|---:|---:|
| Answer correctness | 0.615 | 0.600 | 0.954 | 0.954 | **0.969** |
| Grounded correctness | 0.600 | 0.585 | 0.831 | 0.862 | **0.892** |
| Citation accuracy | 0.944 | 0.924 | 0.914 | 0.906 | **0.917** |
| Citation completeness | 0.948 | 0.938 | 0.957 | 0.983 | **0.966** |
| Groundedness (lexical proxy) | 0.980 | 0.985 | 0.851 | 0.844 | **0.889** |
| Unanswerable detection (n = 11) | 0.909 | 0.909 | 1.000 | 1.000 | **1.000** |
| Items with any failure (of 79) | 28 | 28 | 12 | 9 | **7** |
| Mean answer latency | 113 ms | 118 ms | 2.73 s | 3.88 s | **3.25 s** |

**Mode C (after), failure classes:** 72 ok, 5 `citation_failure`, 2 `answer_generation_failure`,
0 `retrieval_failure`. The seven items are `rabbit_central_colloquial`, `rabbit_summary`,
`king_central`, `water_relationship`, `voc_central`, `mix_after` and `mix_relationship`. Four of
them are central-idea or summary questions, where grounded correctness is lowest (central idea
0.25, n = 4). The answers are correct but cite fewer passages than the annotation expects.

**Fixed between before and after (C):** `rabbit_who`, `king_relationship`, `gazelles_remarriage`,
`sci_central`, `en_summary`. No item regressed.

**Mode B:**
- `gazelles_remarriage` is fixed.
- `rabbit_revenge` changed from ok to `answer_generation_failure`. The extractive answer now cites a
  neighbouring sentence instead of the footprint sentence. Its relevant chunk id changed between
  the 02:09 run and the 15:44 audit run, which was before any of this round's code. The change
  therefore comes from the round-2 chunker change (different chunk boundaries for this book), not
  from this round's fixes. Two checks support this:
  - the item fails identically in the intermediate run `r3a`;
  - hybrid + rerank MRR for it is 0.5 in both runs.
- Mode B is a no-cost fallback. Its weak types are central idea (0/4), definition (0/2) and
  colloquial Arabic (0/4): these need synthesis that extraction cannot do.

### 4.2 Breakdown (after)

| Slice | n | B correct | B grounded | C correct | C grounded |
|---|---:|---:|---:|---:|---:|
| Development | 35 | 0.771 | 0.743 | 0.943 | 0.886 |
| Held-out | 44 | 0.568 | 0.568 | **1.000** | 0.932 |
| Arabic (MSA) | 58 | 0.690 | 0.672 | 0.983 | 0.931 |
| Arabic colloquial | 4 | 0.000 | 0.000 | 0.750 | 0.500 |
| English | 17 | 0.706 | 0.706 | 1.000 | 0.941 |
| Vocalized | 31 | 0.645 | 0.613 | 0.968 | 0.871 |
| Plain | 48 | 0.667 | 0.667 | 0.979 | 0.938 |
| Causal questions | 15 | 0.733 | 0.667 | 1.000 | 1.000 |

In mode C, the held-out split scores at least as well as the development split. That suggests no
overfitting to the development books in the generative path. Vocalized and plain text are within
about 0.07 grounded correctness of each other.

### 4.3 Model usage (mode C, 82 requests per run, 0 failed)

| Run | Requests | Prompt tokens | Cached prompt tokens | Completion tokens |
|---|---:|---:|---:|---:|
| Before | 82 | 119,199 | — | 20,136 |
| After | 82 | 138,118 | 70,016 | 21,935 |

The requests are 69 grounded answers, 7 section analyses and 6 document merges. Passing up to 12
sources to the answer model (section 4.4) raises prompt tokens by about 16%, and over half of the
prompt tokens were served from the provider's prompt cache. Prices are not reported: the benchmark
records tokens, not invoices.

### 4.4 Causal question (user-reported, not in the dataset)

Question: «ما الأسباب التي أدت إلى ضياع الشقراء في الغابة؟», asked about the 100-page book, in
mode C. Source: the scratch A/B run of the same store with the code before and after this round.

| | Before | After |
|---|---|---|
| Routed intent | `general_document_qa` (limit 5) | `causal_qa` (limit 8, plus 3 preceding passages and the event anchor) |
| Context passages | 5 | 11 |
| Status | `not_found_in_document` | `partial_answer` |
| Cited passages | 1 | 4 |
| Content | Says the sources are insufficient. Mentions only the sorcerer's captivity, which is a *later* event | Lists the events before the loss in order: picking lilies until late and tired, the forest's dangerous paths, سمية's plot that sent her through the garden, and the route the parrot laid out past the barrier |

**Root causes, all fixed:**
1. The «ما الأسباب التي أدت إلى» phrasing was not recognized as causal.
2. The answer layer passed at most 6 sources to the model.
3. Retrieval found the event but not the passages leading up to it.

**Remaining weakness:** the parrot's route is a step of the plot, but the answer presents it next
to the direct cause without separating plot from accident. The answer is marked `partial_answer`,
which is honest about this. The 15 dataset causal items were 15/15 correct and grounded both
before and after (mode C), so the fix did not trade dataset accuracy for this case.

## 5. Investigated failures

**`gazelles_remarriage`**: «لماذا وافق الملك حب الرمان على الزواج مرة أخرى؟»
- It was the only item classified `retrieval_failure` in the previous run. Its generated answer
  was, however, correct, grounded and cited (`grounded_correct = true`).
- **Cause:** the classifier judged retrieval by the *un-reranked* hybrid list (Hit@10 = 0). The
  answer path uses hybrid + rerank, which finds the evidence at rank 4 (Hit@5 = 1).
- **Underlying weakness (real):** a vocabulary gap. The question says «وافق … الزواج»; the source
  says «انتهى إلى القبول والإذعان … تزويج». Dense similarity misses it, and only the lexical rerank
  recovers it.
- **Fix (evaluation logic only; the ground truth is unchanged):** failures are now classified by
  the production mode (hybrid + rerank). Misses of the other modes are still reported per item as
  `retrieval_warnings` (here: `dense_miss_at_10`, `hybrid_miss_at_10`).
- **Result:** the item is now `ok`.

**Causal question «ما الأسباب التي أدت إلى ضياع الشقراء في الغابة؟»** (not in the dataset; a
user-reported failure). See section 4.4.

## 6. Limitations of this evaluation

- Ranking metrics at the production chunk size rest on 15 development items from one genre. The
  400-char run widens this to 58 items, but under a non-production chunk size.
- Held-out fixtures are short, author-written texts. They are not human-verified by a second
  annotator.
- Answer correctness is key-term matching against `answer_keys`. Groundedness is a lexical proxy
  (share of answer content stems found in the cited passages), not human judgement.
- The development books were used while tuning the router and answerer, so the development rows
  are optimistic.
- Latency is single-user, on CPU, on the hardware in
  [PERFORMANCE_AND_SCALABILITY_REPORT.md](PERFORMANCE_AND_SCALABILITY_REPORT.md).

## 7. Reproduce

```bash
# Retrieval, production chunk size, three strategies (no model requests)
python -m pyxon_parser.rag_benchmark --mode isolated --chunking fixed,dynamic,auto --no-answers --local \
    --output benchmarks/results/2026-12-01_r3_retrieval_1400chars_fixed-dynamic-auto.json
# Same with 400-char chunks
CHUNK_TARGET_CHARS=400 CHUNK_OVERLAP_CHARS=60 CHUNK_MIN_CHARS=120 python -m pyxon_parser.rag_benchmark \
    --mode isolated --chunking fixed,dynamic,auto --no-answers --local \
    --output benchmarks/results/2026-12-01_r3_retrieval_400chars_fixed-dynamic-auto.json
# Answers: local extractive (B) and generative (C, needs SEMANTIC_* in .env)
python -m pyxon_parser.rag_benchmark --mode isolated --chunking auto --local --output <B.json>
python -m pyxon_parser.rag_benchmark --mode isolated --chunking auto --output <C.json>
# Breakdown and chunking quality
python scripts/benchmark_breakdown.py <report.json> <breakdown.json>
python scripts/chunking_quality.py <out.json> <files...>
```

The dataset, corpus and configuration hashes and the package versions are in
`benchmarks/results/2026-12-01_r3_manifest.json`.
