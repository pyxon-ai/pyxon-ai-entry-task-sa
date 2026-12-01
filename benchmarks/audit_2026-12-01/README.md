# Audit evidence — 2026-12-01

Reproducible evidence for `docs/FINAL_TEST_REPORT.md`, `docs/FINAL_COMPLIANCE_AUDIT.md` and
`docs/REQUIREMENTS_TRACEABILITY.md`. Nothing here contains credentials, local user paths or
copyrighted book text.

## Contents

| Folder | What it holds |
|---|---|
| `test_documents/` | 28 files written for this audit: 7 contents (vocalized Arabic, plain Arabic, English technical, English scientific, mixed Arabic–English, repetitive form, uniform report) × TXT, DOCX, genuine Word 97-2003 DOC and Word-generated PDF |
| `scripts/` | The one-off harnesses that produced the evidence (lint exemptions declared in each header) |
| `evidence/` | Sanitized JSON outputs |

| Evidence file | Produced by |
|---|---|
| `formats_ingestion.json` | `audit_formats.py` — per-file ingestion, fidelity, harakat, timing, SQL = Qdrant counts, invalid inputs |
| `chunking_selection_and_quality.json` | `audit_chunking.py` — automatic selection vs expectation, fixed vs dynamic sizes, sentence ends, coherence proxy, duplication |
| `sql_qdrant_audit.json` | `audit_db.py` — restart persistence, structured queries, idempotent re-upload, simulated Qdrant failure, delete API |
| `rag_live_gpt-5.4-mini.json` | `audit_rag_live.py` — live grounded answers, unanswerables, prompt injection, provider error classes (answers truncated, no keys) |
| `scalability.json` | `audit_scale.py` — throughput, RSS, latency p50/p95 from 3 to 4,025 vectors, reopen time |
| `arabic_cer_native.json` | `benchmarks/ocr/run_ocr_benchmark.py` — CER/WER/DER for `native-glyph-layout` and `pymupdf-raw` |
| `retrieval_rerun_metrics.json` | `python -m pyxon_parser.rag_benchmark --mode isolated --chunking fixed,dynamic,auto --no-answers --local` |
| `answers_local_rerun_metrics.json` | `python -m pyxon_parser.rag_benchmark --mode isolated --chunking auto --local` |

## Regenerating

Run from the repository root with `PYTHONPATH=src`, `PYTHONIOENCODING=utf-8`, `HF_HUB_OFFLINE=1`
(after the embedding model is cached). Every script writes to a fresh temporary store and never
touches `data/` or Qdrant Cloud.

1. `python benchmarks/audit_2026-12-01/scripts/make_docs.py <out_dir>` — TXT and DOCX.
2. `powershell -File benchmarks/audit_2026-12-01/scripts/convert_with_word.ps1 <out_dir>` — DOC and
   PDF via Microsoft Word (Windows with Word installed); `make_pdfs.py` builds the image-only, mixed
   and truncated PDF edge cases.
3. `python …/audit_formats.py`, then `audit_db.py` (reuses the store `audit_formats.py` created), `audit_chunking.py`,
   `audit_scale.py`; `audit_rag_live.py` needs `SEMANTIC_*` variables and spends API tokens
   (≈ 21 requests, ≈ 21 k tokens). Each script's docstring gives its exact arguments.

## Not included

- The four Hindawi books used for regression, OCR and retrieval figures, and the CME295 lecture
  slides: third-party copyrighted files. The scripts expect them in a local `pdfs/` folder
  (`reg_rabbit.pdf`, `reg_king.pdf`, `reg_gazelles.pdf`, `reg_stable.pdf`).
- The unseen 2-page Arabic PDF from the user's own files (private).

## Caveats

- OCR references were transcribed by Claude from page images and are not human-verified.
- Windows trims process working sets between steps, so only the peak RSS values are reliable.
- Coherence is a cosine-similarity proxy over MiniLM embeddings, not human judgement.
