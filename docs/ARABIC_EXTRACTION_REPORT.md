# Arabic PDF extraction: root causes, fix, and measured results

All numbers below were produced on 2026-11-30 on the development machine: Windows 11, 12 logical
CPUs, 16 GB RAM, GTX 1660 Ti 6 GB. The NVIDIA driver supports CUDA ≤ 11.7, so the installed
PyTorch 2.15 is CPU-only and **every OCR number is CPU inference**. Versions: PyMuPDF 1.28.2,
transformers 5.24.1, nuqta-ocr 0.3.0. Nothing here is estimated or copied from a model card unless
it is labelled as such.

## 1. Confirmed root causes

| # | Root cause | Evidence |
|---|---|---|
| 1 | **OCR never ran.** `OCR_PROVIDER` was unset, so the factory returned no provider; the UI listed OCR engines that were never executed. | Every stored page had `extraction_engine = native-pymupdf`, `ocr_provider = None`, `ocr_processed_pages = []`. |
| 2 | **Ligature internals reversed.** The PDFs (Aspose/iTextSharp) paint glyphs in visual LTR order. A ligature glyph (`ير`, `ين`) carries a logically ordered multi-code-point ToUnicode string; generic extraction reverses the stream *per code point* and therefore reverses the inside of each ligature. | `كبيرة → كبِريَة`, `أميرة → أَمِريَة`, `المسكين → المسكِنيُ`, `ساعتين → ساعتَنيِْ`, `الخير → الخَريِْ`, `نصيرا → نصِريًا`. In the glyph trace the continuation code point has glyph id −1. |
| 3 | **No space glyphs.** Words are separated only by 3–4 pt gaps; MuPDF's space heuristic misses some. | `الفصلالثاني`, `تنجومنْأَخطارِالغابةِ`, `أَبوزِياد`, `أَنأَمِريَته`. |
| 4 | **Harakat displaced.** Harakat are zero-width glyphs emitted immediately *before* their base (≈95 % of unambiguous cases); after reversal, word-final marks land on the next word. | `قدّر َفي`, `ِالأمل`. |
| 5 | **Display normalizer inserted spaces.** NFKC maps isolated-haraka presentation forms (e.g. U+FC60) to `U+0020 + marks`. | `NFKC(U+FC60) = 0020 064E 0651`. |
| 6 | **Regex-only structure.** Publisher detection only looked at pages ≤ 2; the publisher block is on page 4, so its address became the section of every following chunk; page numbers ("11", "12") also became sections. | Stored chunk sections `يو رك ها وس، شييتستريت …` in three books. |
| 7 | ToUnicode maps the book's Arabic-Indic digit glyphs `١٥` to ASCII `15`. | Text-layer limitation; only OCR can recover the printed digit shapes. |
| 8 | Invisible glyph ids 0–3 (positioning glyphs with no ToUnicode) leak U+FFFD into words on some pages. | `تَ��حْ�كُ��مْ` on gazelles p. 8; 24 + 76 such glyphs in two books. |

Corruption therefore originates in **raw extraction ordering/segmentation**, then is **worsened by
reconstruction/normalization** (cause 5 and the old regex repairs): on the 10 benchmark pages the
legacy pipeline output is worse than raw PyMuPDF (CER without diacritics 0.143 vs 0.072).

## 2. Runtime extraction path

*Before:* Streamlit → `DocumentPipeline.ingest` → `DocumentParser._pdf` (PyMuPDF `get_text("words")`
→ `reconstruct_pdf_line` regex repair) → `AdaptivePageExtractor.improve_pdf` with provider `None`
(OCR silently skipped) → `normalize_for_display` (NFKC). No caching was involved; the running app
(PIDs 27588/45964) used this repository's `src` and `data/pyxon.db`, with embedded Qdrant at
`data/qdrant` (no `QDRANT_URL` in its environment; `.env` is not loaded by the code).

*After:* `DocumentParser.native_pdf_pages` → `pdf_layout.page_clusters` (texttrace glyph
clusters) → document-level mark-stream convention → `page_lines` (mark attachment, lam-alef
constraints, gap-based words, simplified UBA) → bracket mirroring if shape-encoded →
`group_blocks` → `structure.classify_document` → `AdaptivePageExtractor.improve_pdf(mode)` →
`attach_page_spans` → chunker → `validate_provenance` → SQLite + Qdrant. Per page, the stored
record names the engine, model, version, time, gate signals, selection and fallback reason.

## 3. Engines: installed, executed, not executed

| Engine | Installed | Executed | Notes |
|---|---|---|---|
| PyMuPDF raw `get_text` | yes | yes (benchmark) | baseline |
| pypdf 7.2 | yes | yes (benchmark) | |
| pdfplumber 0.11 | yes | yes (benchmark) | |
| Legacy pipeline (original code) | yes | yes (benchmark, subprocess) | "before" |
| **Native glyph layout (new)** | — | yes (benchmark, all 4 books, pipeline) | default |
| **Nuqta OCR 0.8B** (`SalahALHaismawi/Nuqta-Arabic-OCR-0.8B`, Apache-2.0, via `nuqta-ocr`) | yes | **yes** (benchmark + end-to-end pipeline) | CPU, fp32 |
| Nuqta OCR 4B | no | no | ≈ 8 GB of bf16 weights (4 B parameters × 2 bytes, arithmetic, not measured): does not fit the 6 GB GPU; the 0.8B model already needs ~7 min/page on this CPU |
| PaddleOCR, Falcon OCR, Qari OCR | no | no | adapters exist; not installed, not benchmarked |
| Mistral OCR | no | no | paid remote API; optional |

## 4. Before / after samples

غزلان الغابة, physical page 15 (the passage behind most reported words):

| Version | Text |
|---|---|
| Legacy pipeline (stored before) | `َالفصلالثاني / ثم َّقد َّر في نفسهِأَنأَمِريَته قد تنجومنْأَخطارِالغابةِوَلايصيبها أَذًى؛ فكانَذَلك` |
| Raw PyMuPDF | `َاﻟﻔﺼﻞ اﻟﺜﺎﻧﻲ / ﺛُﻢﱠﻗَﺪﱠر َﰲ ِﻧَﻔْﺴِﻪ ِأَنﱠ أَﻣِريَﺗَﻪ ُﻗَﺪ ْ…` |
| Native glyph layout (after) | `الفصل الثاني / ثُمَّ قَدَّرَ فِي نَفْسِهِ أَنَّ أَمِيرَتَهُ قَدْ تَنْجُو مِنْ أَخْطارِ الْغابَةِ وَلا يُصِيبُها أَذًى؛ فَكانَ` |

في الإصطبل, page 7: legacy `تم ه يد / يسرُّني أَنْأُهدِيَإِليك — أَي ُّها القارِئُالص َّغِري` → after
`تَمْهِيد / يَسُرُّنِي أَنْ أُهْدِيَ إِلَيْكَ — أَيُّهَا الْقَارِئُ الصَّغِيرُ`.

The ten reported corruptions (`benchmarks/ocr/reported_corruptions.json`): every corrupted form
exists in the legacy index; in the new output all ten correct forms occur (e.g. `أبو زياد` ×10,
`المسكين` ×12, `ساعتين` ×1, `تنجو من أخطار الغابة` ×1) and no corrupted form remains. The
production parser contains no text from these books; a regression test
(`test_reported_corruptions_are_repaired_in_real_books`) checks this against the real PDFs when
`PYXON_ARABIC_BOOKS` is set.

## 5. CER / WER comparison

Reproduce with `python benchmarks/ocr/summarize.py` (`results.json`). Means per page. Ground
truth caveats in section 13.

**Held-out, all 7 pages (no decision used these pages; references not adjudicated):**

| Engine | CER (diac.) | CER (no diac.) | WER (diac.) | WER (no diac.) | boundary P / R | missing / halluc. | order err. |
|---|---:|---:|---:|---:|---:|---:|---:|
| Legacy pipeline (before) | 0.329 | 0.137 | 0.974 | 0.772 | 0.700 / 0.534 | 0.736 / 0.657 | 0.008 |
| PyMuPDF raw | 0.184 | 0.069 | 0.951 | 0.450 | 0.920 / 0.724 | 0.448 / 0.304 | 0.001 |
| pypdf | 0.288 | 0.333 | 0.983 | 0.981 | 0.373 / 0.074 | 0.979 / 0.896 | 0.202 |
| pdfplumber | 0.873 | 0.931 | 2.467 | 2.307 | 0.057 / 0.133 | 0.949 / 0.978 | 0.305 |
| **Native glyph layout (after)** | **0.0073** | **0.0015** | **0.052** | **0.0066** | **0.996 / 0.996** | 0.007 / 0.007 | 0.000 |

**Held-out pages on which Nuqta finished (gazelles_7, gazelles_27; 2 pages):** the remaining five
held-out OCR runs were stopped by the environment because the machine ran low on memory; they
were not rerun and are not reported.

| Engine | CER (diac.) | CER (no diac.) | WER (diac.) | WER (no diac.) | boundary P / R | DER | s / page |
|---|---:|---:|---:|---:|---:|---:|---:|
| Legacy pipeline | 0.332 | 0.141 | 0.982 | 0.776 | 0.677 / 0.539 | 0.482 | — |
| Native glyph layout | 0.0083 | 0.0021 | 0.067 | 0.010 | 0.998 / 0.998 | 0.013 | see §12 |
| Nuqta 0.8B @ 300 DPI (CPU) | 0.0094 | 0.0013 | 0.068 | 0.0038 | 1.000 / 0.998 | 0.016 | 356 |

**Development pages (3; references adjudicated, which favours native and Nuqta, see §13):**

| Engine | CER (diac.) | CER (no diac.) | WER (no diac.) | DER | s / page |
|---|---:|---:|---:|---:|---:|
| Legacy pipeline | 0.317 | 0.155 | 0.804 | 0.407 | — |
| Native glyph layout | 0.0017 | 0.0011 | 0.0035 | 0.0019 | — |
| Nuqta 0.8B @ 200 DPI | 0.0040 | 0.0021 | 0.0096 | 0.0036 | 408 |
| Nuqta 0.8B @ 250 DPI | 0.0042 | 0.0022 | 0.0123 | 0.0049 | 388 |
| Nuqta 0.8B @ 300 DPI | 0.0033 | 0.0019 | 0.0099 | 0.0035 | 361 |

DPI was chosen on the development pages only: 300 DPI had the lowest CER and DER (differences are
small; Nuqta resizes every page to ~2.4 MP internally). No page looped (Nuqta loop guard never
fired). Nuqta's process peak working set was 3.8 GB (CPU, fp32); model load ≈ 160 s.

End-to-end pipeline run (`benchmarks/ocr/pipeline_forced_ocr_rabbit_8.json`): `ingest` with
Nuqta forced on الأرنب الذكي page 8 (a born-digital page) ran OCR (109 s), selected it
("فُرض OCR لهذه الصفحة"), agreement with native 0.4 % CER, segmented the OCR text into the native
blocks (header, 3 paragraphs, page number), stored all four text representations and produced
valid provenance. On that page OCR CER was 0.0043 vs native 0.0065.

**Interpretation.** For these born-digital books the repaired text layer is as accurate as the
best available OCR, essentially free, and keeps exact geometry; Nuqta is slightly better at word
level without diacritics on the held-out pair (it reads printed digits and avoids the last native
mark slips) and slightly worse on diacritics. The production default is therefore `auto`: native
glyph layout, OCR only for pages that fail the gate or lack text (covers, scans), with `ocr` and
`compare` available per document or per page from the inspector.

## 6. Diacritics

DER definition and alignment: `benchmarks/ocr/README.md` and `ocr_eval.py`. Held-out (7 pages):

| Engine | DER | mark recall | invented marks / 100 letters |
|---|---:|---:|---:|
| Legacy pipeline | 0.473 | 0.345 | 2.26 |
| PyMuPDF raw | 0.072 | 0.940 | 3.80 |
| Native glyph layout | **0.012** | **0.986** | 0.47 |

On the two held-out OCR pages Nuqta's DER is 0.016 (mark recall 0.980, 0.33 invented marks /
100 letters) vs 0.013 for native. PyMuPDF raw has a low DER only because DER is computed over
letters aligned to an identical letter; its displaced marks show up as invented marks and in WER.

**Quality gate.** Validated on every page with ≥ 200 characters of the four books
(`benchmarks/ocr/gate_validation.json`): legacy stored text 154/154 pages flagged (median score
0.28), raw PyMuPDF 164/164 flagged (median 0.32), glyph-layout text 0/164 flagged (min 0.87).
The gate uses orthographic signals, not only invalid characters.

## 7. Structure validation

Classification uses the document's body font size (character-weighted mode), relative size,
boldness, page position, repetition across pages, numbering, the position of the first content
page, and image adjacency (`structure.py`). Result on the four books (native glyph layout):

| Book | publisher_metadata | copyright | contents | chapter / section headings | header + page_number | dialogue |
|---|---:|---:|---:|---:|---:|---:|
| غزلان الغابة | 12 | 2 | 2 | 10 / 57 | 43 + 43 | 1 |
| الملك النجار | 12 | 2 | 2 | 4 / 0 (+1 subtitle) | 14 + 14 | 83 |
| في الإصطبل | 12 | 2 | 4 | 12 / 86 | 77 + 77 | 418 |
| الأرنب الذكي | 12 | 2 | 0 | 1 / 10 | 7 + 7 | 0 |

* The publisher address (`يوركهاوس، شييتستريت، وندسور …`) is `publisher_metadata` in every book
  and is no longer any chunk's section; page numbers are `page_number` and running heads
  (`الفصل الخامس` at the top of a page) are `header`; both are excluded from chunks.
* Chunk sections are now `chapter › section`, e.g. `الفصل الثاني › (2) الْغابَةُ الْمَسْحُورَةُ`.
* Front matter is one separate chunk per book (`content_role = front_matter`), so it is searchable
  but never mixed with story text and never summarized.
* Known misclassifications: the glossary of في الإصطبل (`كَلِمَةٌ: شَرْحٌ` lines) is labelled
  `dialogue`; image-only covers produce no blocks (they are flagged `unresolved` instead).

## 8. Provenance validation

Every chunk carries `page_start`, `page_end`, `source_pages` (all contributing pages),
`block_kinds`, `content_role`, `extraction_engines` and `source_spans`
(`{page, start, end, field: "display_text", block_order}`), where `display_text` is exactly the
page text stored in `document_pages`. `provenance.validate_provenance` runs on every ingest:

| Book | chunks | spans checked | span errors | page-bound errors | content pages / uncovered | blocks checked against page geometry / failed |
|---|---:|---:|---:|---:|---:|---:|
| غزلان الغابة | 94 | 425 | 0 | 0 | 56 / 0 | 395 / 0 |
| الملك النجار | 24 | 182 | 0 | 0 | 21 / 0 | 174 / 0 |
| في الإصطبل | 159 | 855 | 0 | 0 | 92 / 0 | 811 / 0 |
| الأرنب الذكي | 12 | 55 | 0 | 0 | 10 / 0 | 54 / 0 |

The geometry check compares the multiset of letters of each block with the letters the PDF paints
inside the block's bounding box on that physical page (order-independent, so the corrupt text
layer can still serve as evidence of *which* letters are there). It ties every chunk to a region
of the page image; it is not an OCR comparison. OCR-selected blocks are not geometry-checked.

## 9. Reprocessing

`python -m pyxon_parser.reprocess` was run on a copy of the live data (`data/pyxon.db` +
`data/qdrant`; the live embedded Qdrant is locked by the running Streamlit process). Logs:
`benchmarks/ocr/reprocessing/`.

| Document | before (version, chunks = vectors, page rows) | after |
|---|---|---|
| في الإصطبل | parser-4, 118 = 118, 100 | parser-5, 159 = 159, 100 |
| غزلان الغابة | parser-4, 69 = 69, 66 | parser-5, 94 = 94, 66 |
| الملك النجار | parser-4, 23 = 23, 26 | parser-5, 24 = 24, 26 |
| الأرنب الذكي | parser-3, 27 = 27, **0** (no stored source) | parser-5, 12 = 12, 14 (source matched by SHA-256 from `--source`) |
| fall25-cme295-lecture7 (unrelated) | 80 = 80 | **unchanged**, 80 = 80 |

Total vectors after: 369 = 80 + 159 + 94 + 24 + 12, zero orphan vectors, zero chunks without a
vector, provenance valid, no uncovered content page. A second run skipped all four documents
(idempotent); bumping the chunker version made them stale again and the next run rebuilt them.
A backup of the live database was written to `data/pyxon.backup-before-reprocess-2026-11-30.db`
before any reprocessing.

**Live store (2026-11-30, later run).** The Streamlit app was stopped, `data/qdrant` was backed up
to `data/qdrant.backup-before-reprocess-2026-11-30/`, and the four books were reprocessed in place
by name (`--document … --mode auto`, rabbit via `--source`); log:
`benchmarks/ocr/reprocessing/reprocess_live_2026-11-30.txt`. Result is identical to the copy run:
369 SQL chunks = 369 Qdrant points = 369 FTS rows, 0 duplicate or orphan ids, 0 orphan page rows.
fall25-cme295-lecture7 is byte-identical before/after (document row, 80 chunk rows, 80 vectors and
payloads). Its 11 within-document repeated chunk texts (repeated slide builds) predate this run.
Do **not** run `--all-pdf`: re-ingesting lecture7 with the current structure classifier yields
23 chunks, all `front_matter`, no keywords and no summary (see section 13).

## 10. Modified and added files

* New: `src/pyxon_parser/pdf_layout.py`, `structure.py`, `provenance.py`, `reprocess.py`,
  `ocr_eval.py`; `tests/test_layout_structure.py`; `benchmarks/ocr/run_ocr_benchmark.py`,
  `ground_truth/*.txt` (10 pages), `ADJUDICATION.md`, `gate_validation.json`,
  `reported_corruptions.json`, `reprocessing/`, `results.json`, `predictions.jsonl`; this report.
* Changed: `extraction.py` (gate, modes, Nuqta adapter, candidate selection, Windows temp-file
  fix in the Paddle adapter), `parsers.py` (native glyph-layout path, page spans), `arabic.py`
  (`canonicalize_arabic`, safe display normalization), `chunking.py`, `analysis.py` (named
  entities separate from keywords), `summarization.py`, `storage.py` (per-page fields,
  `reconstructed_native_text`, pipeline version, vector id listing), `pipeline.py`, `models.py`,
  `app.py` (modes, Nuqta, DPI 200/250/300, page inspector, per-page reprocess with any engine,
  server API keys no longer placed in widget values), `pyproject.toml`, `README.md`,
  `benchmarks/ocr/README.md`, `tests/test_extraction.py`, `tests/test_pipeline_storage_retrieval.py`.

## 11. Commands

```bash
pip install -e ".[dev,benchmark,ocr-nuqta]"
pytest                                             # 66 tests (the real-book test skips without PYXON_ARABIC_BOOKS)
PYXON_ARABIC_BOOKS=path/to/pdfs pytest tests/test_layout_structure.py   # real-book regression
LEGACY_SRC=path/to/original/src python benchmarks/ocr/run_ocr_benchmark.py --pdf-dir path/to/pdfs \
    --engines legacy-pipeline,native-glyph-layout,pymupdf-raw,pypdf,pdfplumber,nuqta-0.8b@300
python -m pyxon_parser.reprocess --list
python -m pyxon_parser.reprocess --document "<name>" --mode auto [--ocr nuqta --dpi 300] [--source pdfs/]
EXTRACTION_MODE=auto OCR_PROVIDER=nuqta OCR_DPI=300 streamlit run app.py
```

## 12. Deployment requirements

| Profile | Extra install | Disk | RAM | Latency (this machine) |
|---|---|---|---|---|
| Lightweight native (default, demo) | none | embedder 458 MB | not measured separately | ~75 ms/page (92-page book parsed in 6.9 s; the benchmark's s/page re-parses the whole book per page because the mark convention is learned per document) |
| Local OCR, Nuqta 0.8B | `.[ocr-nuqta]` (torch, transformers) | +1.7 GB weights | process peak 3.8 GB (CPU fp32) | model load ~160 s once; 2–9 min/page on CPU (mean 356–408 s); GPU strongly recommended |
| Adaptive (`auto`) | as above, optional | — | OCR loads lazily only when a page fails the gate | native cost unless a page is routed |
| Remote (Mistral) | none | — | — | network-bound; paid; document leaves the deployment |

No paid API is required. The free Render plan in `render.yaml` suits only the native profile;
CPU Nuqta OCR is too slow for interactive use and should run as an offline reprocessing job or on
a CUDA GPU (the Linux fast kernels `flash-linear-attention` / `causal_conv1d` were unavailable on
this Windows machine, so all timings use the slower reference kernels).

## 13. Remaining limitations

* **Ground truth** is an AI-assisted transcription from page images, not human-verified; 23 errors were
  found on the development pages. Held-out pages may contain similar errors (mostly added vowels),
  which would inflate every engine's diacritic error equally.
* **Held-out OCR is incomplete.** Nuqta finished 2 of the 7 held-out pages before the run was
  stopped for low system memory; the other 5 were not rerun. Resume with
  `run_ocr_benchmark.py --pages king_9,king_20,stable_7,stable_23,rabbit_8 --engines nuqta-0.8b@300`
  (the runner skips finished pages).
* **No unseen documents.** All evaluation pages come from the four reported books (same publisher
  and producer). The glyph-layout method is general for PDFs that draw glyphs in visual order with
  ToUnicode, but it is not yet measured on other producers, scanned PDFs or two-column layouts.
* Arabic-Indic digits are ASCII in the text layer (`15` for printed `١٥`); native text keeps the
  text layer's digits.
* Residual mark misattachments, mainly in larger heading fonts (e.g. `المَْسْلَاةِ`, `إلََى`),
  DER ≈ 1–2 % on body text.
* Covers are image-only: without an OCR engine configured they are flagged `unresolved`.
* Only Nuqta 0.8B was executed. Nuqta 4B, PaddleOCR, Falcon OCR, Qari OCR and Mistral OCR were not
  installed or measured; no claim is made about them. Line-level OCR was not evaluated.
* OCR text is segmented into the native blocks by alignment; on pages where native text is absent
  the OCR lines become plain body blocks without layout classification.
* **Unseen documents (measured 2026-11-30, scratch store, native/auto, no OCR configured).**
  Two Word-produced Arabic PDFs: letters match the PDF text layer 100 % (order-independent), but
  tanween-alef order is wrong (`جها ازا` for `جهازًا`, `إدارياا`) and the gate does not flag it.
  An Arabic Word 2010 book with a broken font encoding: 108/116 pages flagged unresolved (correct;
  needs OCR), 36/38 chunks classified `front_matter`. An iOS-Quartz Arabic summary: Persian/Urdu
  code points (`ی`, `ھ`) kept, 10/40 pages unresolved. LeNet (two-column English): text complete,
  but extractive-summary sentences mix the two columns, keywords are stop-word bigrams, and
  provenance reports geometry failures on cover/metadata blocks. Slide decks (cme295 lecture 7
  and 8): **every chunk is classified `front_matter`**, so no keywords and no summary. The
  structure classifier is tuned to the Hindawi book layout and does not generalize.
* **Local extractive answerer (`semantic.py`, no model).** It used to require every
  non-stop-word question term verbatim in one sentence, with Arabic-only stop words: after
  reprocessing, retrieval had the answering passage in the top 5 for 9/9 book questions, but only
  1/9 was answered, and 2/12 questions on unseen documents. It now matches light-stemmed terms
  (clitics, articles, ی/ھ/ة variants), ignores Arabic and English function words, requires ≥ 60 %
  of terms (all when ≤ 2), may answer from up to 3 adjacent sentences (not for where/when/how
  many/from-where questions), ranks by rarity-weighted coverage, routes «من أين» as origin and
  prefers definition sentences for English "what is". Measured on the live store: the 9 tuning
  questions 9/9 (every cited chunk contains the answer); **questions not used for tuning**: 10/11
  on the books and 15/17 on unseen documents, including 10/10 unanswerable questions correctly
  refused. Remaining misses: implicit reasons («لعدله» for «لماذا»), answers whose subject is on
  an earlier line (`أنشأ ديوان الجند` without «عمر»), and acronym expansions split by slide layout
  (BLEU). On column-interleaved text (LeNet) answers inherit the extraction disorder.
* The glossary in في الإصطبل is labelled `dialogue`; keyword lists still contain some
  function-word bigrams; entity extraction only covers speaker labels and «quoted» names.
