# Security audit — 2026-12-01

Method: [cloudflare/security-audit-skill](https://github.com/cloudflare/security-audit-skill),
applied manually (source review, quick profile). A finding is **confirmed** only after a bounded
local reproduction; anything that depends on facts outside the source is **needs validation**
and has no severity. Defense-in-depth gaps are hardening notes, not vulnerabilities.

**Deviation from the skill:** the skill runs target code only inside an OS-enforced sandbox
(no network, resource limits). That is not available on this Windows host. Reproductions ran
against an isolated temporary SQLite/Qdrant store, a loopback-only fake model endpoint
(`127.0.0.1`, dummy key) and the Streamlit app on `localhost`. No paid API, external service or
production data was touched, and no stress testing was done.

## Scope and trust boundaries

- **Principals:** the operator (environment, server keys) and the visitor. With `DEMO_MODE=1`,
  visitors are mutually untrusted on a shared instance; without it the app is single-user.
- **Entry surfaces:**
  - file uploads (PDF/DOC/DOCX/TXT, 25 MB);
  - the bundled sample picker;
  - sidebar settings (model endpoint URL, model name, API key, timeout, OCR engine);
  - chat questions;
  - document management (delete);
  - the health tab.
- **Sinks:**
  - the PyMuPDF, python-docx and `antiword` subprocess parsers;
  - SQLite with FTS5, and Qdrant;
  - outbound HTTP to the model endpoint and to Mistral OCR;
  - Streamlit HTML rendering;
  - server-paid model requests.

## Confirmed findings (all fixed)

| # | Severity | Title | Boundary | Result before the fix |
|---|---|---|---|---|
| 1 | medium | Any demo visitor could delete documents shared with other visitors | visitor → other visitors' data | A fresh session that uploaded nothing deleted a sample another session had analysed |
| 2 | medium | Server-key request cap reset on every page reload | visitor → operator's paid API | After the cap was reached, a reload restored model access |
| 3 | medium | Cap counted actions, not requests | visitor → operator's paid API | One action under a cap of 1 sent 2 requests; long documents send one per section |

### 1. Cross-visitor deletion of shared documents (demo mode)

- **Where:** [app.py](../app.py), the document management section.
- **Cause:** the delete list was `visible_documents()`, which in demo mode includes every bundled
  sample for every visitor. The intended rule is that a visitor manages only their own uploads.
- **Reproduction:** session A analysed `english_technical_guide.pdf` from the sample picker.
  A new browser session B, with no uploads, opened "إدارة المستندات (2)", selected that
  document, confirmed and deleted it. The app reported «حُذف المستند من قاعدتي البيانات», and
  the document was gone for every visitor.
- **Fix:** in demo mode only documents in the session's `owned_documents` that are not samples
  can be deleted. Samples are recognised by **id**, which is derived from the content hash
  (`sample_document_ids()`), so re-uploading a sample's bytes under another name does not bypass
  the rule. Visibility uses the same id set.
- **After the fix:** no delete control is offered for samples. Verified in the browser.

### 2. Per-session request cap reset by reload

- **Where:** [app.py](../app.py), the sidebar budget check.
- **Cause:** the counter lived only in `st.session_state`, and every reload or new tab is a new
  Streamlit session, so the cap limited nothing.
- **Reproduction:** with `DEMO_MAX_SERVER_LLM_CALLS=1`, the in-session warning «بلغت هذه الجلسة
  الحد المسموح…» appeared after one action. After a reload the warning was gone, the model was
  active again, and further requests reached the endpoint (fake-endpoint counter 2 → 4).
- **Fix:** a process-wide rolling 24-hour cap shared by all visitors
  (`DEMO_MAX_SERVER_LLM_CALLS_PER_DAY`, `render.yaml`: 500), alongside the per-session cap
  (`render.yaml`: 30).
- **After the fix:** with a session cap of 1 and a daily cap of 2, three sessions produced
  exactly 2 requests in total, and the third session was in local mode from its first page load.

### 3. Cap counted actions, not requests

- **Where:**
  - [app.py](../app.py): the old `note_server_llm_call`;
  - [document_analysis.py](../src/pyxon_parser/document_analysis.py): section analysis
    (parallel, with retries).
- **Cause:** one call was counted per button press. A document analysis sends one request per
  section plus retries, so the cap could be overshot in proportion to document size.
- **Reproduction:** one sample analysis with a cap of 1 sent 2 requests to the fake endpoint.
- **Fix:**
  - `RequestBudget` and `set_request_budgets` in
    [llm_client.py](../src/pyxon_parser/llm_client.py) reserve every request in all active
    budgets, all or nothing, **before** any network I/O.
  - Section workers run in a copy of the caller's context, so the budgets also apply inside the
    thread pool.
  - A refused request raises `budget_exhausted`, which is not retried. Indexing still completes,
    answers fall back to local mode, and the analysis reports «بلغ هذا العرض الحد المسموح…».
- **After the fix:** the same analysis sent exactly 1 request.
- **Regression tests:** [tests/test_security_fixes.py](../tests/test_security_fixes.py) (6 tests):
  - refusal before the network;
  - all-or-nothing reservation;
  - unlimited when 0 or unset;
  - the rolling window;
  - the cap holds across 10 parallel sections (3 sent, 7 refused);
  - local fallback.

An earlier review the same day also found and fixed one issue: the per-page OCR reprocess
control bypassed the demo's native-only OCR restriction and could use the server Mistral key.
That control is now hidden in demo mode, and the server Mistral key is never used there.
After this audit, one more issue was found and fixed. The raw JSON dump under "تفاصيل الفحص"
in the health tab still showed `search_test.probe_document`, another visitor's file name. It now
gets the same redaction as the summary line.

## Needs validation (no severity)

| Claim | Blocker | Validation plan |
|---|---|---|
| A DOCX decompression bomb or a PDF with a very large page count can exhaust memory or time on the 2 GB host | Requires resource-exhaustion testing, which needs a sandbox | In a container limited to 2 GB, upload a 25 MB DOCX that expands to more than 2 GB and a 25 MB PDF with about 50k empty pages; watch RSS and wall time. If the container crashes, add an uncompressed-size check before python-docx and a page cap before layout analysis. |
| A visitor who already has the exact bytes of another visitor's private upload gains ownership of that record (ids come from content hashes) and can delete it | Not reproduced; requires possession of the identical file | Two sessions upload the same non-sample file; check whether session B can delete it while session A still lists it. If so, keep per-session ownership of each upload and do not delete a record other sessions still own. |
| The Streamlit XSRF and WebSocket origin checks hold behind the Render proxy | Deployment fact | On the deployed URL, try a cross-origin upload POST and a cross-origin WebSocket from another origin; expect both to be refused. |
| The SSRF guard does not classify CGNAT `100.64.0.0/10` or NAT64 `64:ff9b::/96` as non-public | Depends on the host network | On the deployment host, check whether either range reaches internal services. If so, add both ranges to `_non_public`. |

## Hardening notes (not vulnerabilities)

- Expander labels and section captions render Markdown from model output or document headings.
  They are escaped for HTML but can display links or images. The impact is limited to the
  visitor's own session.
- The "model usage this session" panel reads the cached pipeline's usage tracker, which is shared
  by visitors with identical settings, so it can show other visitors' request and token counts
  (no content). Consider per-session accounting.
- Dependencies are version ranges without a lockfile. Pin them for reproducible, auditable
  deployments.

## Checked and found safe (rejected candidates)

- **Server API key sent to a visitor-chosen endpoint:** the environment key is used only when the
  endpoint equals the configured `SEMANTIC_BASE_URL` ([app.py](../app.py) sidebar).
- **SSRF through the model URL:**
  - the scheme is restricted to http and https;
  - `SEMANTIC_BLOCK_PRIVATE_HOSTS=1` rejects non-public resolutions, and the peer address is
    checked again after connecting (DNS rebinding);
  - redirects are not followed and environment proxies are ignored.
- **Mistral OCR endpoint:** set from the environment only.
- **SQL and FTS5 injection:** all queries are parameterised, and FTS tokens are individually
  quoted with `"` escaped.
- **HTML injection:** every document or model string rendered with `unsafe_allow_html` goes
  through `html.escape` or `safe_arabic`.
- **Command injection through DOC parsing:** `antiword` receives an argument list, a temporary
  file path and a 30 s timeout. No shell is used.
- **Cross-visitor retrieval in demo mode:** the chat document options come from
  `visible_documents()`, and search is always scoped to the selected document.
- **Secrets:** none in files tracked or pending in git. `.env` is in `.gitignore` and
  `.dockerignore`, and server keys are never put into widget values.

## Verification

- 221 tests passed, 3 skipped.
- `ruff check` and `ruff format --check` are clean.
- Browser reproductions were run before and after the fixes on an isolated instance, as described
  above.
