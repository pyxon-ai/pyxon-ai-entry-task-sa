# Security review — final submission check (2026-12-01)

This review builds on the full audit in [SECURITY_AUDIT_2026-12-01.md](SECURITY_AUDIT_2026-12-01.md)
(method, trust boundaries, three confirmed and fixed findings, open validation items). It does not
repeat that audit. It covers what changed since then, and the release checks a reviewer needs
before anything is committed or deployed.

## 1. Credentials and secrets

| Check | Method | Result |
|---|---|---|
| Secrets in files that would be committed (211 files: tracked + untracked) | Regex scan for OpenAI-style keys, JWTs, AWS and GitHub tokens, and inline `api_key = "…"` | **None.** The one match is the fake `sk-test-…` constant in `tests/test_llm_client.py`. |
| Secrets in git history | `git log --all -p` scanned for the same patterns and the Qdrant Cloud host | **None.** History is the two upstream commits. |
| `.env`, databases and vector stores excluded | `.gitignore` / `.dockerignore` | `.env`, `data/*.db`, `data/qdrant/`, `data/qdrant.backup-*/`, `data/uploads/` and `.streamlit/secrets.toml` are ignored. |
| Local paths or user names in docs and benchmark outputs | Scan for user-profile, temp and scratch paths | **None.** |
| Keys in logs or UI | Code review: keys are read from the environment, never written to widget values, and provider errors are sanitized (`ProviderError.as_dict`) | No exposure found. |

**Rotation:** no committed credential was found, so no rotation is required by this review. The
OpenAI, Mistral and Qdrant Cloud keys exist only in the local `.env`. Rotate them if that file was
ever shared, and set them as host secrets (not in `render.yaml`) when deploying.

## 2. Changes since the audit

| Change | Security-relevant property | Status |
|---|---|---|
| Two-stage ingestion and the timing display (`processing_timings`, `app.py`) | Values are numbers and fixed Arabic labels, rendered through `metric_grid`, which `html.escape`s every value | Safe |
| Causal context expansion (`SQLStore.preceding_chunks`, `DocumentPipeline._with_preceding_context`) | Parameterised SQL. Expansion stays inside the anchor chunk's own document, which was already scoped to the selected document, so no cross-document or cross-visitor retrieval is possible | Safe |
| The answer receives up to 12 sources (was 6–8) | More document text per request: about +4–6k characters per causal question. The demo request caps (`RequestBudget`) count requests, not tokens, so token cost per request is higher but still bounded | Accepted. Noted for the demo budget |
| Causal question patterns (`question_analysis.py`) | Regular expressions on normalized questions only, with no nested quantifiers (`.*` once) | No ReDoS risk found |
| Benchmark and profiling scripts (`scripts/*.py`) | Write only to temporary directories and `benchmarks/results/`. They set `QDRANT_URL=""` so they never reach Qdrant Cloud. They read the application database read-only (`source_content`) | Safe |

### 2.1 Endpoint guard default (fixed in this round)

An automated review flagged that the SSRF guard for the editable model endpoint was **fail-open**:
it was active only when `SEMANTIC_BLOCK_PRIVATE_HOSTS=1` was set. That variable is in `render.yaml`
but was not in the Docker image, so a deployment of the image on another host would have run
unguarded.

**Fix:**
- The guard is now on whenever `DEMO_MODE=1`.
- The Docker image sets `SEMANTIC_BLOCK_PRIVATE_HOSTS=1`.
- An explicit `SEMANTIC_BLOCK_PRIVATE_HOSTS=0` (or `SEMANTIC_ALLOWED_HOSTS`) still allows a local
  Ollama.
- The pre-flight resolution uses the scheme's default port (80 for `http`).
- Link-local addresses (169.254.0.0/16, fe80::/10, which include cloud metadata) are refused
  **always**, even with the guard off. This applies to both literal hosts and the connected peer,
  unless the host is explicitly allow-listed.
- Regression tests: `test_endpoint_guard_is_on_by_default_in_demo_mode` and
  `test_link_local_metadata_endpoint_is_always_refused`.
- **Kept:** provider error details may include up to 200 characters of a non-JSON response body.
  With non-public targets refused, the endpoint is one the user chose and could fetch directly, so
  this exposes nothing new.

The second part of the suggestion was already in place. The server key is never sent to a
user-edited endpoint: `app.py` uses it only when the base URL equals the server-configured one.

## 3. Data handling

- **Qdrant Cloud:** this review only read from it (`database_health`: 7 documents, 364 chunks,
  synchronized, 0 missing/orphaned/stale vectors). No document was uploaded or deleted, and the
  collection was not altered.
- **OpenAI requests made during this work:**
  - the generative benchmark (mode C), which sends retrieved excerpts of the benchmark corpus.
    That corpus is the held-out fixtures in `benchmarks/corpus` plus the four development books
    already stored in the application database;
  - one UI check on the bundled 2-page sample;
  - three before/after answers for the causal investigation.

  This is the same provider and data flow that the application already uses for those
  documents. No new external service was introduced.
- **Benchmark artifacts include generated answers.** Answers to questions about the development
  books quote short passages of those books, which are third-party Hindawi editions. The books
  themselves are not committed. Decide whether answer texts of the `dev_arabic_literary` set
  should be committed; the metrics do not need them.

## 4. Open items (unchanged from the audit, still need a deployment to validate)

- Resource exhaustion (DOCX decompression bomb, very large PDFs) on the 2 GB host.
- Streamlit XSRF and WebSocket origin checks behind the Render proxy.
- CGNAT / NAT64 ranges in the SSRF guard.
- Dependencies use version ranges without a lockfile. Pin them before a reproducible deployment.

## 5. Verdict

No secret is exposed in the working tree or history. No new vulnerability was introduced by this
round's changes. The audit's three findings remain fixed (regression tests in
`tests/test_security_fixes.py` pass). Deployment-dependent checks remain open, because nothing has
been deployed.
