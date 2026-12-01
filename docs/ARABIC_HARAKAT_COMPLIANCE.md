# Arabic harakat compliance — 2026-12-01

This report covers how Arabic diacritics (harakat: fatha, damma, kasra, sukun, shadda, the three
tanween forms, dagger alef and Quranic annotation marks U+0610–U+061A, U+064B–U+065F, U+0670,
U+06D6–U+06ED) move through the system:

- extraction from PDF, DOC, DOCX and TXT;
- SQL storage, fixed and dynamic chunking, embeddings and Qdrant;
- retrieval, previews, citations, copy text, the page inspector and model answers.

All numbers come from `python -m pyxon_parser.harakat_benchmark` (`benchmarks/harakat/results.json`)
and from the OCR benchmark reproduction (`benchmarks/harakat/heldout_reproduction.json`), run on
2026-12-01.

## 1. Text representations (kept separate)

| Representation | Where | Marks | Used for |
|---|---|---|---|
| Source bytes | `documents.source_content` | as uploaded | re-processing, provenance |
| Raw page text | `document_pages.raw_text` | as extracted | audit, inspector |
| Display text | `document_pages.display_text`, `chunks.text` | **all kept**, logical order, NFC, no presentation forms | previews, citations, copy, embeddings, model context |
| Retrieval text | `chunks.normalized_text`, FTS5 | removed (`normalize_for_search`), alef/ya unified | sparse index and query matching only |

Rules:

- **Storage is logical, never visual.** Visual reshaping and presentation forms (U+FB50–U+FDFF,
  U+FE70–U+FEFF) are mapped back to logical letters during canonicalization, and bidi controls and
  tatweel are removed. No visually reordered text is ever stored.
- **Display modes are view-only.** The «source / partial / none» display modes
  (`format_arabic_display`) change only what is shown. They are never used for storage, offsets,
  retrieval or embeddings.

## 2. Extraction fidelity per format

The reference is `benchmarks/harakat/reference_ar_vocalized.txt` (13 lines, 904 characters,
343 marks). The four test files were generated from that same text
(`benchmarks/audit_2026-12-01/scripts/make_docs.py`):

- DOCX and TXT by python-docx;
- DOC and PDF by Microsoft Word.

Table-cell delimiters are removed from both sides before scoring because they are layout, not
text.

| Format | CER (with marks) | CER (no marks) | DER | Mark precision | Mark recall | Mark F1 | Misattached | Detached | Duplicated | Marks (ref → extracted) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TXT | 0 | 0 | 0 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 343 → 343 |
| DOCX | 0 | 0 | 0 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 343 → 343 |
| DOC | 0 | 0 | 0 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 343 → 343 |
| PDF (before fix) | 0.110 | 0.094 | 0.071 | 0.997 | 0.893 | 0.942 | 0 | 1 | 0 | 343 → 309 |
| **PDF (after fix)** | **0.072** | 0.094 | **0.002** | **0.997** | **0.997** | **0.997** | 0 | **0** | 0 | 343 → 343 |

### Defects found and fixed (reproducible, narrow)

**1. Heading marks dropped from Word-generated PDFs.**

- **Cause:** for its bold Calibri headings, Word gives each zero-width mark glyph, and the space
  glyph beside it, its own origin, raised up to 10 pt above the letters.
  `pdf_layout._group_lines` grouped all glyphs by baseline. The raised marks and spaces therefore
  formed a separate "line" with no letters, and the marks were lost. 34 of the 50 heading marks
  disappeared («الفصلُ الأولُ» instead of «الْفَصْلُ الْأَوَّلُ»). Only marks with a non-zero
  glyph width, such as the final damma, survived.
- **Fix:** lines are grouped by base letters only. Each mark and space is then placed on the line
  whose vertical band contains it, or else the nearest one.

**2. A sukun attached to a guillemet.**

- **Cause:** a sukun drawn over the edge of «»» was attached to the punctuation glyph, which split
  «قَالَتْ» into «قَالَت«ْ».
- **Fix:** harakat attach only to letters. Punctuation, digits and brackets carry marks only on a
  line that has no letters.

**No regression.** Both changes were checked against the previous code:

- all 179 pages of the four benchmark books extract **byte-identically**;
- every other PDF in `samples/` and the audit set is unchanged;
- the 10 reference pages give identical metrics.

**Remaining PDF difference (documented, not fixed).** The remaining CER (0.072) and word-boundary
recall (0.83) of this PDF come from two layout issues, not from harakat:

- **Neutral punctuation:** Word draws the punctuation after a clause (`.`, `:`, `!`, «») in a
  fallback font next to the following word. The geometric engine reproduces the page as drawn
  («وَالتَّمْرِ .قَالَ»).
- **Table cells:** cells are read in visual order, and one cell word is split at a glyph gap
  («السِّ لْعَةُ»).

Fixing either requires changing the reading-order logic of the extraction engine. The task
forbids redesigning that engine, and the issues do not affect marks.

### Historical CER reproduction (book pages)

`benchmarks/ocr/run_ocr_benchmark.py --engines native-glyph-layout` was run against a **fresh**
predictions file, so the pages were re-extracted with the current code
(`heldout_reproduction.json`).

| Split | Pages | CER (marks) | CER (no marks) | WER (no marks) | DER | Mark P / R / F1 | Misattached per page | Detached | Duplicated |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| Held-out | 7 | **0.0073** | 0.0015 | 0.0066 | **0.0116** | 0.992 / 0.986 / 0.989 | 1.29 | 0 | 0 |
| Development | 3 | 0.0017 | 0.0011 | 0.0035 | 0.0019 | — / 0.998 / 0.998 | 0.33 | 0 | 0 |

The held-out CER 0.0073 and DER 0.0116 reproduce the historical values in
`benchmarks/ocr/results.json` exactly.

**Reference provenance.** The page references were transcribed by an AI assistant from page
images and are **not human-verified**:

- development pages were adjudicated on high-resolution crops;
- held-out pages were not.

See `benchmarks/ocr/README.md`. The vocalized test document above is a reference *by
construction* for extraction, because the files were generated from it. Its vocalization was
also written by an AI assistant and has not been reviewed by a linguist. These benchmarks
measure whether marks **survive the pipeline**, not whether they are linguistically correct.

## 3. Storage round trip (extract → SQL → chunks → Qdrant → restart → retrieve → display → copy)

All five Arabic test documents (the four formats plus `samples/arabic_harakat.txt`) were ingested
into an isolated SQLite and embedded Qdrant store, with fixed and with dynamic chunking.
220-character chunks were used, so every document spans several chunks and boundaries are
exercised. The stores were then closed and reopened as on an app restart.

| Check | Fixed | Dynamic |
|---|---|---|
| Chunk text byte-identical after restart | 5/5 documents | 5/5 |
| SQL chunk ids == Qdrant point ids | 5/5 | 5/5 |
| Chunk is a verbatim span of the document (no mark lost, moved or added) | all chunks | all chunks |
| No chunk starts with a combining mark | all chunks | all chunks |
| No chunk ends between a letter and its marks | all chunks | all chunks |
| Display text keeps every mark | all chunks | all chunks |
| Copy text (the rendered `st.code` text) keeps every mark | all chunks | all chunks |
| NFC-stable | all chunks | all chunks |
| Marks per vocalized document after ingestion | 343 (each format) | 343 |

**Grapheme-safe truncation.** Four places shortened Arabic text with a plain `text[:n]`, which can
cut a letter off its marks:

- the citation excerpt in the UI;
- the local-mode evidence list;
- the model context per source;
- concept descriptions.

They now use `arabic.truncate_graphemes`, which never ends inside a letter-plus-marks cluster and
prefers a word boundary. A regression test checks every cut length from 5 to 199 characters.

## 4. Diacritic-insensitive retrieval

**Method.** Queries are the first five words of every prose clause of the reference (12 spans),
issued against each vocalized document in three forms produced by deterministic mark removal:

- **full:** as in the source;
- **partial:** shadda only;
- **none:** no marks.

No model generated or vocalized any query. The relevant chunk is the one containing the span.
Documents with fewer than 3 chunks are excluded, and Recall@5 is not reported because a document
has about 5 chunks.

**Results** (n = 39 queries per form with fixed chunking, 42 with dynamic):

| Chunking · strategy | Recall@1 full / partial / none | MRR full / partial / none | Top-5 overlap full↔partial, full↔none |
|---|---|---|---|
| fixed · dense | 0.23 / 0.23 / 0.18 | 0.49 / 0.52 / 0.47 | 1.00, 1.00 |
| fixed · sparse | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00, 1.00 |
| fixed · hybrid | 0.79 / 0.87 / 0.87 | 0.88 / 0.93 / 0.93 | 1.00, 1.00 |
| fixed · hybrid+rerank | **1.00 / 1.00 / 1.00** | **1.00 / 1.00 / 1.00** | 1.00, 1.00 |
| dynamic · dense | 0.05 / 0.00 / 0.02 | 0.37 / 0.35 / 0.37 | 1.00, 1.00 |
| dynamic · sparse | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00, 1.00 |
| dynamic · hybrid | 0.69 / 0.74 / 0.74 | 0.84 / 0.87 / 0.87 | 1.00, 1.00 |
| dynamic · hybrid+rerank | **1.00 / 1.00 / 1.00** | **1.00 / 1.00 / 1.00** | 1.00, 1.00 |

**Reading the results:**

- **Sparse retrieval is fully diacritic-insensitive.** The FTS index and the query use the same
  mark-free form, so all three forms produce one identical search string (a unit test asserts
  this).
- **Dense retrieval is weak on short verbatim spans in this test, but stable across forms.**
  The embeddings are computed on the vocalized display text, and dense scores shift slightly
  with the marks.
- **The default pipeline (hybrid + rerank) gives the same result for all three forms.**

**Caveat.** The spans are verbatim source text, which favours lexical matching. These numbers
measure diacritic sensitivity, not general answer quality.

**The task's example question on the real book.** The three forms supplied with the task:

- «كَيْفَ تَمَكَّنَ الْأَرْنَبُ مِنَ النَّجَاةِ؟»
- «كيف تمكّن الأرنب من النّجاة؟»
- «كيف تمكن الأرنب من النجاة؟»

They were run against the rabbit book (10 chunks; not redistributed):

- **Top-1:** every strategy returns the same chunk for all three forms.
- **Top-5 overlap:** sparse 1.00; dense, hybrid and hybrid+rerank 0.67, where one lower-ranked
  chunk differs.

There are no relevance labels for this question, so this shows agreement between the forms, not
accuracy.

**Embedding input is unchanged.** The embedding model and its input (display text with marks) were
not changed. Embedding mark-free text could make dense retrieval fully mark-invariant, but it
requires re-embedding every collection and a measured retrieval comparison first. Hybrid+rerank
already reaches the same results for all forms.

## 5. Source text versus generated text

- **Source passages:** citations, excerpts, the page inspector and copy buttons show stored source
  text (display representation). They are never passed through a model.
- **Model answers** are labelled as answers and shown apart from the cited source excerpts. The
  answer prompt now also says: quote source wording exactly as written and **never add harakat
  that are not in the source**.
- **No automatic vocalization:** the system never adds harakat to unvocalized source text. The
  «partial / none» display modes only hide marks.

## 6. Typography (checked in the running app)

Checked on an isolated instance with the vocalized PDF sample:

- **Font:** `.arabic` blocks render in **Noto Naskh Arabic** (loaded), with fallbacks Amiri, then
  IBM Plex Sans Arabic. The interface itself uses IBM Plex Sans Arabic.
- **Layout:** `direction: rtl`, `unicode-bidi: plaintext`, `line-height: 2.05` (32.8 px at
  16 px).
- **No clipping:** `overflow: visible`, and the rendered height never clipped content
  (`scrollHeight ≤ clientHeight`).
- **Mark count:** the two chunk previews hold 149 + 194 = **343 marks**, every mark of the
  document.

The vocalized headings, which were bare before the fix, render with their harakat.

## 7. Regression tests

`tests/test_harakat_regression.py` (12 test functions, 13 cases), plus `tests/test_performance_cache.py` for the
storage side:

- raised zero-width marks and spaces stay on their letters' line, and separate physical lines are
  not merged;
- marks never attach to punctuation next to a letter;
- TXT, DOCX (and DOC when `antiword` is installed) preserve every mark exactly;
- the Word PDF keeps heading and body marks (DER < 0.01, mark recall > 0.99, no detached marks);
- the new metrics distinguish omissions, additions and one-letter shifts;
- small chunks are verbatim, grapheme-safe spans that keep all marks;
- query forms are deterministic and map to one search form;
- display and copy text keep marks, and only display modes hide them;
- truncation never separates a letter from its marks.

## 8. Final-round checks (2026-12-01)

### Suspected extraction defects checked against the page image

Three words in the extracted *غزلان الغابة* text looked under-vocalized: «ثُمَ» (no shadda),
«وَبَعَثتْ» (no fatha on the ث) and «إِليْها» (no fatha on the lam). PDF page 17 was rendered at
500 dpi and each word was compared with the extraction.

| Extracted | Page image | Verdict |
|---|---|---|
| «ثُمَ أَهْدَتْ» | «ثُمَ» drawn with damma and fatha, **no shadda**; the next paragraph on the same page has «ثُمَّ أَمَرَتْ» with a shadda | Faithful to the source |
| «وَبَعَثتْ» | no fatha on the ث | Faithful to the source |
| «إِليْها» | no fatha on the lam | Faithful to the source |

The book is partially vocalized: the typesetter omitted some marks. The extractor reproduces the
page and does not add marks (section 5). No code change was made.

### Limitations rechecked

| Limitation | Status in this round | Evidence |
|---|---|---|
| Heading marks in Word-generated PDFs | **Fixed** | Section 2, defect 1. DER 0.071 → 0.0022 |
| Neutral punctuation in Word PDFs drawn next to the following word | **Open** (reading-order engine; redesign out of scope) | Section 2, remaining PDF difference |
| Table cells read in visual order in Word PDFs | **Open** (same reason). DOCX tables stay in reading order | Section 2 |
| Printed vs PDF page numbers | **By design.** Citations, the page inspector and `page_start` use the PDF page index (1-based). In the four benchmark books the printed folio equals the PDF index (page 16 shows «١٦»). Other publishers may differ, and the UI labels the value «صفحة PDF» | `app.py` metrics, the page inspector |
| Glossary / dialogue block classification | **Not re-verified this round.** Dialogue is detected from a bold speaker label (`structure.py`). No glossary-specific kind exists, so glossary entries are body text | `structure.py` |
| Three query forms (full / partial / none) | **Verified** (section 4): sparse and hybrid+rerank Recall@1 = 1.0 for every form; the three variants of the rabbit-book question return the same top-1 | `benchmarks/harakat/results.json` |

## 9. Reproduce

```bash
python -m pyxon_parser.harakat_benchmark --out benchmarks/harakat/results.json \
    [--book path/to/rabbit.pdf]
python benchmarks/ocr/run_ocr_benchmark.py --pdf-dir <books> --engines native-glyph-layout \
    --pages gazelles_7,gazelles_27,king_9,king_20,stable_7,stable_23,rabbit_8 \
    --predictions fresh_predictions.jsonl --report benchmarks/harakat/heldout_reproduction.json
pytest tests/test_harakat_regression.py
```
