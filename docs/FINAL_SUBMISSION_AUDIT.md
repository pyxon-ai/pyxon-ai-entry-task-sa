# Final submission audit (2026-12-01, round 3)

**Scope:** the branch `codex/pyxon-rag-solution` (working tree, uncommitted).

**Requirements source:** the upstream `README.md` at commit `84f6fd5`.

**Companion documents:**
- [REQUIREMENTS_TRACEABILITY.md](REQUIREMENTS_TRACEABILITY.md): per-requirement status.
- [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md)
- [PERFORMANCE_AND_SCALABILITY_REPORT.md](PERFORMANCE_AND_SCALABILITY_REPORT.md)
- [ARABIC_HARAKAT_COMPLIANCE.md](ARABIC_HARAKAT_COMPLIANCE.md)
- [SECURITY_REVIEW.md](SECURITY_REVIEW.md)
- [PR_DESCRIPTION.md](PR_DESCRIPTION.md)

Every statement below is backed by a command that was run in this round, or by a file in
`benchmarks/results/2026-12-01_r3_*`.

## 1. Verdict

**CONDITIONALLY READY — code and documentation ready, submission blocked by external actions.**

The implementation, tests, benchmarks and documentation meet the task's technical requirements.
The project is **not READY FOR SUBMISSION**, because the upstream template marks the following as
mandatory and they do not exist yet:

1. a fork of the upstream repository (R26);
2. a live, accessible demo (R27, R28);
3. a demo link (R31);
4. contact information in the PR (R30);
5. the PR itself (R29).

**Technically, the project is ready for deployment approval.** The Docker image was built and
smoke-tested in this round (section 2a). What remains is the deployment configuration, which needs
you:
- a hosting account;
- secrets set on the host;
- a separate Qdrant collection for the demo.

## 2a. Docker verification (this round)

**Build:**
- `docker build` (Docker 29.4.1) succeeded.
- The Dockerfile now installs CPU-only PyTorch before the package. The default Linux wheel pulled
  about 3 GB of CUDA libraries that a CPU host never uses.
- Image size: 4.64 GB as reported by Docker. Of that, site-packages are 1.9 GB and the baked model
  is 458 MB.

**Container run** (`--memory 2g`, `DEMO_MODE=1`, no keys):
- `/_stcore/health` returned 200.
- The UI loaded.
- The sample `arabic_vocalized_story.doc` was ingested through `antiword` inside the image: Arabic,
  105 words, 2 chunks, dynamic strategy, ready in 0.4 s.
- The question «بكم درهماً اشترى سليم من سوق المدينة؟» was answered in local mode with harakat
  intact («كِتَابُ النُّجُومِ … ١٢٠ دِرْهَمًا») and citation [1].
- Memory after the answer: 799 MiB of 2 GiB.
- The container logs showed no errors.

## 2. What this round fixed (evidence-based, targeted)

| Problem | Root cause | Fix | Evidence |
|---|---|---|---|
| A single "processing time" mixed retrieval readiness with LLM analysis | One timer around both stages | `processing_timings()` reports ready, semantic and total time separately, plus per-stage times, cache status and a processing state. The UI shows four separate metrics | Unit test. In the browser: ready 0.5 s, semantic 16.0 s, total 16.4 s; second open: cache hit, 0 requests |
| A causal question («ما الأسباب التي أدت إلى …») answered "not found" | (1) The phrasing was routed as general QA, limit 5. (2) The answer layer passed ≤ 6 sources. (3) The passages before the event were missing | Causal patterns. Up to 12 sources. Preceding-passage expansion (span 3, configurable), applied only when a model is configured | 16 tests in `test_causal_context.py`. Before/after: `not_found_in_document` → `partial_answer` with 4 cited passages (BENCHMARK_REPORT §4.4) |
| `gazelles_remarriage` classified as a retrieval failure although its answer was correct | The classifier used un-reranked hybrid; production uses hybrid + rerank (rank 4) | Classify by the production mode; report other-mode misses as `retrieval_warnings`. Ground truth unchanged | Unit test; item now `ok` |
| Chunk count for one book changed from 94 to 87 | The round-2 cross-section merge (intended) | None needed. Explained and reproduced by ablation | `2026-12-01_r3_chunking_quality.json`: coverage 1.0, 0 provenance errors on 18 documents |
| Suspected harakat errors («ثُمَ», «وَبَعَثتْ», «إِليْها») | None: these marks are in the source | None. Verified on a 500-dpi render of page 17 | ARABIC_HARAKAT_COMPLIANCE §8 |
| Preflight *partial* (35/79 valid) | The held-out fixtures were not in the live index | Benchmarks run in `--mode isolated` (fresh store; the live data is read-only) | 79/79 valid |

No core component was redesigned. No Graph RAG or RAPTOR was added, and no dependency was added.

## 3. Final measurements (this round)

| Area | Result |
|---|---|
| Tests | 265 passed, 3 skipped (books folder not set; 2 live-provider tests opt-in). `ruff check` and `ruff format --check` clean |
| Retrieval, 1,400 chars (n = 15) | dynamic hybrid + rerank: MRR 0.658, Hit@1 0.467, nDCG@10 0.715; fixed: MRR 0.554 |
| Retrieval, 400 chars (n = 58) | MRR 0.801, Hit@1 0.724 |
| Answers C (`gpt-5.4-mini`) | Correctness 0.954 → 0.969. Grounded correctness 0.831 → 0.892. Unanswerable detection 1.000. Failures 12 → 7. 82 requests, 0 failed |
| Answers B (local) | Correctness 0.615 → 0.600 and grounded correctness 0.600 → 0.585, both one item. `gazelles_remarriage` fixed. `rabbit_revenge` regressed through the round-2 chunk boundaries, not this round (BENCHMARK_REPORT §4.1) |
| Ready time (warm median of 5) | 26-page PDF 2.8 s; 100-page PDF 15.5 s; 11 files 1.7 s. Model load 20–24 s per process |
| Memory | 1.21 GB after model load; peak ≤ 1.42 GB |
| Scale | hybrid + rerank p50 41 → 71 ms from 1 to 3,940 vectors |
| Live Qdrant Cloud (read-only) | 7 documents, 364 chunks, synchronized, 0 missing/orphaned/stale vectors |
| Security | No secret in the tree or in git history. Round-3 changes reviewed; no new finding |

"Before" for the answers is the start-of-day run, which also predates the round-2 changes.

## 4. Requirement status

From REQUIREMENTS_TRACEABILITY.md, round 3:

| Status | Count | Requirements |
|---|---:|---|
| PASS | 26 | |
| PARTIAL | 7 | R01, R02, R05, R07, R13, R15, R24 |
| FAIL | 4 | R26 (fork), R27 (online demo), R28 (demo for testers), R31 (demo link) |
| BLOCKED | 3 | R29 (PR), R30 (contact), R40 (deadline confirmation) |

All four FAIL items and all three BLOCKED items depend on actions outside the code.

## 5. Known limitations (documented, not hidden)

- Ranking at the production chunk size rests on 15 development items. The held-out fixtures fit in
  a single chunk at that size.
- Answer correctness is measured by key-term matching, and groundedness by a lexical proxy. No
  human evaluation was done.
- Central-idea and summary answers under-cite.
- Causal answers can blur the distinction between plot steps and direct causes; they are marked
  partial.
- Local extractive mode cannot synthesize (colloquial and central-idea questions: 0/4).
- Mixed-direction PDF lines can be reordered incorrectly.
- Concurrency was not load-tested. XSRF/WebSocket behaviour behind the proxy, resource exhaustion
  on a 2 GB host, and dependency pinning need a deployment to validate.

## 6. Repository hygiene before committing

- **Size:** 224 untracked or modified entries. `benchmarks/results/` is about 11 MB of JSON.
  Consider committing only the `2026-12-01_r3_*` set and the files the docs cite.
- **Book text in benchmark outputs:** answer texts for `dev_arabic_literary` quote short passages
  of third-party Hindawi books. Decide whether to commit them; the metrics do not need them.
- **Outdated root draft:** the root `PR_DESCRIPTION.md` is an older, shorter draft. `docs/PR_DESCRIPTION.md`
  is current. Keep one.
- **Uncommitted secrets:** `.env`, the databases and the vector stores are git-ignored.

## 7. Actions that need your approval

| # | Action | Type |
|---|---|---|
| 1 | Provide the contact email or phone for the PR | Data you supply |
| 2 | Create a fork under your GitHub account and push the branch | GitHub write |
| 3 | Commit (proposed message in `docs/PROPOSED_COMMIT_MESSAGE.txt`) | Local git write |
| 4 | ~~Build and smoke-test the Docker image~~ Done (section 2a) | Local |
| 5 | Choose a host (e.g. Render, 2 GB plan), set secrets there, and use a separate Qdrant collection for the demo | Deployment, possible cost |
| 6 | Deploy, verify the URL, and add it to the PR | Deployment |
| 7 | Confirm the deadline with Pyxon AI | External |
| 8 | Open the PR on the upstream repository | Publication |
