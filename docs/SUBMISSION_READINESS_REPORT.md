# Submission Readiness Report

Audit date: 2026-12-01 · Branch: `codex/pyxon-rag-solution` (uncommitted working tree).

## 1. Verdict

**NOT READY — DEPLOYMENT OR FUNCTIONAL BLOCKER**

The core system is substantial and largely works: Arabic book extraction is excellent (held-out CER
0.73 %, DER 1.16 %), fixed and dynamic chunking are selected automatically, SQLite and Qdrant are
linked and verified in sync (including Qdrant Cloud), and grounded RAG with citations works with the
live model for TXT and PDF. It cannot be submitted yet because the mandatory online demo and pull
request do not exist, and two mandatory functions fail in verification: DOC parsing and DOCX
question answering. A UI crash also interrupts the main user journey.

## 2. Requirement counts

From [REQUIREMENTS_TRACEABILITY.md](REQUIREMENTS_TRACEABILITY.md):

| Status | Mandatory (40) |
|---|---:|
| PASS | 13 |
| PARTIAL | 16 |
| FAIL | 8 |
| BLOCKED | 3 |

Optional: hybrid retrieval implemented and verified; OCR implemented in `benchmarks/ocr/` but not
verified in the app; RAPTOR and Graph RAG absent.

## 3. Blockers (P0)

| # | Blocker | Location | Estimated effort |
|---|---|---|---|
| 1 | DOCX answers rejected by citation validation (raw ZIP bytes decoded as text) | `pipeline.py:712–716` | 1–2 h incl. regression test |
| 2 | DOC fails on Windows (temp file still open); no explicit UTF-8 mapping for antiword; Linux path unverified | `parsers.py:270–290` | 2–4 h incl. Docker verification |
| 3 | UI crash after analysis (dict passed to `safe_arabic`) | `app.py:781–783` | 0.5–1 h incl. test |
| 4 | No online demo | `Dockerfile`, `render.yaml` | 0.5–1 day (see §5) |
| 5 | No fork, no commit, no PR | git | ≈ 1 h after approval |
| 6 | Contact details missing from the PR | `PR_DESCRIPTION.md` | candidate supplies them |
| 7 | Upstream deadline (2026-02-02 13:00 Amman) has passed | — | confirm with Pyxon AI |

Also required before submission (P1, cheap): fix `ruff check` (I001, ≈ 10 min) so CI is green, and
replace stale benchmark numbers in README/PR (≈ 1–2 h).

## 4. Effort ranges

Assumptions: one developer familiar with the codebase; no redesign of the glyph-layout engine; the
existing test suite and OCR benchmark are re-run after each change; hosting account and API budget
available.

| Scope | Range |
|---|---|
| P0 code fixes (items 1–3) + CI lint | 0.5–1 day |
| P0 complete (code + deployment + PR) | 1.5–3 days |
| Front-matter classification for non-book PDFs | 0.5–2 days |
| Word-PDF ligature/diacritic + bidi repair | 1–3 days |
| Heading detection in TXT/Word PDFs | 0.5–1 day |
| Benchmarks: memory, throughput, scalability, coherence | 0.5–1 day |
| Reproducible public benchmark corpus with test split | 1–2 days |
| Demo safeguards (rate limit, budget, per-session store) | 0.5–1 day |
| **P0 + P1 total** | **≈ 5–10 days** |

## 5. Deployment plan

Measured needs: ≈ 1.2 GB RSS after loading the embedding model, 1.46 GB peak during PDF ingestion,
≈ 60 s cold start, CPU only.

1. **Host:** a Docker host with ≥ 2 GB RAM — e.g. Hugging Face Spaces (Docker SDK, CPU tier) or a
   Render paid instance with ≥ 2 GB. The current `render.yaml` free plan (512 MB) is insufficient.
2. **Image:** fix DOC handling first; keep `antiword` and `LANG=C.UTF-8`; copy `benchmarks/` (the dataset path
   is fixed to `benchmarks/datasets` in `rag_benchmark.py:34`) so the benchmark tab works; add a
   sample-document picker (Arabic with diacritics), which the upstream note on the demo asks for; pre-download the embedding model at build
   time to shorten cold start; set `client.showErrorDetails=false`.
3. **Storage:** Qdrant Cloud (already synchronized) via `QDRANT_URL` + `QDRANT_API_KEY` secrets; a
   persistent disk or volume for SQLite, or seed it at start from sample documents.
4. **LLM:** `SEMANTIC_API_KEY` (with `SEMANTIC_MODEL`, `SEMANTIC_BASE_URL`) as host secrets only; add a per-session request limit and a hard
   provider budget; allow local extractive mode as the fallback.
5. **Isolation:** per-session upload namespace or a periodic reset; the shared store currently has
   no delete.
6. **Smoke test after deploy:** upload one TXT, DOCX, DOC and PDF; ask one question each; open the
   database-health tab (expect `synchronized`); record the URL in the PR.

None of these steps was executed in this audit (no deployment without authorization).

## 6. Pull request readiness

- `origin` points to `pyxon-ai/pyxon-ai-entry-task-sa`; the fork `AbdlrhmanDev/pyxon-ai-entry-task-sa`
  does not exist. Only `README.md` is tracked; all code is untracked.
- [PR_DESCRIPTION.md](PR_DESCRIPTION.md) follows the official template with verified numbers;
  its contact and demo fields are marked as blockers.
- `.env` is git-ignored and no secret was found in files that would be committed.
- Not done (awaiting authorization): fork, commit, push, PR, deployment.

## 7. Post-audit remediation (2026-12-01)

Fixed and verified the same day (details: FINAL_TEST_REPORT §12):

| Blocker | Status |
|---|---|
| 1 DOCX answers rejected | **fixed** — validated live on DOCX, DOC and cp1256 TXT |
| 2 DOC on Windows / UTF-8 mapping | **fixed on Windows** — 7/7 `.doc` files ingest with harakat; Docker image still to be verified |
| 3 UI crash after analysis | **fixed** — verified in the browser |
| CI lint | **fixed** — ruff check and format clean; 174 passed, 3 skipped |

Counts after remediation: PASS 15 · PARTIAL 16 · FAIL 6 · BLOCKED 3.

Remaining P0: online demo (≥ 2 GB host, Docker build and DOC smoke test), fork + commit + PR,
contact details, deadline confirmation. The verdict is unchanged —
**NOT READY — DEPLOYMENT OR FUNCTIONAL BLOCKER** — because the mandatory demo and PR do not exist
yet; no known functional P0 remains.

## 8. Remediation round 2 (2026-12-01)

Done and verified (FINAL_TEST_REPORT §13): memory, throughput and scalability benchmark with README
results; structure fixes for non-book PDFs and slides; heading detection; clitic-aware Arabic
search; sample picker, delete and demo isolation in the UI; Dockerfile (model baked in, tracebacks
hidden, `.dockerignore`) and `render.yaml` (2 GB plan, `DEMO_MODE`, secrets via dashboard).

Counts: **PASS 22 · PARTIAL 11 · FAIL 4 · BLOCKED 3**.

Remaining blockers are all outside the code: fork + commit + PR (needs authorization), online demo
(needs a hosting account; Docker build not yet verified because the Docker engine was not running),
contact details, deadline confirmation. Verdict: **NOT READY — DEPLOYMENT OR FUNCTIONAL BLOCKER**
until the demo is online; no known functional P0 remains in the code.
