# Arabic extraction benchmark

## Data

`ground_truth/<book>_<page>.txt` holds 10 physical pages from four Hindawi children's books
(الملك النجار `king`, الأرنب الذكي `rabbit`, غزلان الغابة `gazelles`, في الإصطبل `stable`).

* **Provenance of the references.** They were transcribed by Claude from 200-DPI renders of the
  page images, read in half-page crops, as written (only printed diacritics). They are **not
  human-verified**. Native PDF extraction was never used to produce them.
* **Split.** Development (used to pick DPI and inspect errors): `gazelles_15`, `king_15`,
  `stable_15`. Held-out (never used for any decision): `gazelles_7`, `gazelles_27`, `king_9`,
  `king_20`, `stable_7`, `stable_23`, `rabbit_8`.
* **Adjudication.** On the development pages only, words where both the glyph-layout native text
  and Nuqta OCR disagreed with the reference were re-checked on 300–500 DPI crops; 23 of 24 were
  transcription errors and were corrected (`ADJUDICATION.md`). Because these two engines
  triggered the review, post-adjudication development scores favour them. Held-out references are
  left unadjudicated, so held-out numbers are the primary result.
* **Unseen documents.** No further Arabic PDFs with references were available (hindawi.org refuses
  automated downloads). The held-out pages come from the same four books, so this is not a
  cross-publisher evaluation. See the limitations below.

The book PDFs are not committed (copyright). Pass their folder with `--pdf-dir` using the file
names `king.pdf`, `rabbit.pdf`, `gazelles.pdf`, `stable.pdf`.

## Metrics (`src/pyxon_parser/ocr_eval.py`)

Both texts are canonicalized first: per-character presentation-form compatibility mapping, NFKC,
NFC, removal of tatweel and bidi controls, tanween-fath placement and whitespace collapse.

| metric | definition |
|---|---|
| CER with / without diacritics | Levenshtein distance over characters / reference length; "without" removes all marks first |
| WER with / without diacritics | same over whitespace tokens |
| word-boundary P / R | boundaries (positions between letters, counted on mark-free letter sequences) aligned by Levenshtein opcodes and compared as sets |
| DER | base letters are aligned; over reference letters aligned to an identical hypothesis letter, the fraction whose set of attached marks differs (letters without marks count, so a missing or invented mark is an error) |
| mark recall, invented marks / 100 letters | split of the DER errors into omissions and additions |
| detached / duplicate / combining-order marks | observable Unicode mark defects in the hypothesis; no linguistic correction is inferred |
| missing / hallucinated text | 1 − multiset word overlap (without diacritics) / reference or hypothesis word count |
| reading-order error | 1 − LCS(ref words, hyp words) / multiset overlap: shared words that appear out of order |
| latency, memory | wall time per page; process peak working set (`psutil`) |

## Running

```bash
pip install -e ".[benchmark,ocr-nuqta]"
LEGACY_SRC=/path/to/original/src \
python benchmarks/ocr/run_ocr_benchmark.py --pdf-dir path/to/pdfs \
    --engines legacy-pipeline,native-glyph-layout,pymupdf-raw,pypdf,pdfplumber,nuqta-0.8b@200
```

The runner is resumable (`predictions.jsonl`). Engines that fail are recorded with the error and
never scored. `legacy-pipeline` runs the original parser in a subprocess as the "before" baseline.

Results: `results.json`; analysis and the reproduction of every number is in
`docs/ARABIC_EXTRACTION_REPORT.md`.
