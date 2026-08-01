# Pyxon AI — Junior Engineer Entry Task

Document parser + RAG pipeline for PDF/DOCX/TXT files, with automatic
chunking strategy selection and Arabic diacritic support.

## What's in here

- `src/parser.py` — reads PDF/DOCX/TXT, splits into paragraphs, flags anything that looks like a heading
- `src/chunker.py` — decides fixed vs. dynamic chunking, then splits
- `src/content_analysis.py` — asks the LLM to genuinely read each document and extract its topic, key concepts, and a summary
- `src/embeddings.py` — turns chunks into vectors (two backends, see below)
- `src/vector_store.py` — Chroma wrapper
- `src/sql_store.py` — SQLite wrapper for document/chunk metadata (including topic/concepts/summary)
- `src/pipeline.py` — runs parse → chunk → embed → analyze → store end to end
- `src/rag.py` — retrieval, plus the `generate_fn` hook for plugging in an LLM
- `src/llm.py` — three working `generate_fn` implementations (Groq, Gemini, Anthropic) — picks whichever's configured
- `benchmark/run_benchmark.py` — tests all of the above
- `demo/app.py` — Streamlit UI for uploading a file and querying it

## Setup

```bash
pip install -r requirements.txt
python -m benchmark.run_benchmark
streamlit run demo/app.py
```

## How the chunking decision works

I didn't want to just hardcode a strategy, so the decision is based on two
signals pulled out during parsing: how many paragraphs look like headings,
and how much paragraph length varies. A document with real structure
(headings) *and* uneven paragraph lengths — a book, mixed chapters — gets
dynamic chunking: it splits on the headings first, and only falls back to
size-based splitting if a section is still too long on its own. A short or
uniform document — a form, a one-pager — gets fixed chunking, since there's
no structure worth exploiting.

This is a heuristic, not a trained classifier. Given the timeline I went
with something explainable over something fancier. Can walk through what a
learned version would look like if that comes up.

**A real bug I found testing this against an actual resume/CV, not just my
own sample docs:** PDF text extraction routinely drops the blank-line
spacing that would normally separate one section from the next, so a
resume can extract as a single giant paragraph with almost no structural
signal at all. That was forcing fixed chunking, which sliced straight
through unrelated CV entries — one chunk would end one project's bullets
and start the next project's title mid-chunk. Fixed it by adding date-range
detection (`Aug 2023 - Nov 2023`, `Jan 2024 - Present`) as a second
structural signal in `parser.py` — a strong, general marker that a new
dated entry is starting, true for resumes but also timelines and
changelogs — plus a corresponding fix in `chunker.py`: when *most*
paragraphs are themselves individually-headed entries (as with one
paragraph per resume project), that's real structure on its own even
though the paragraphs are similar in length, so it now qualifies for
dynamic chunking without needing the length-variance signal too. Covered
by a dedicated benchmark check (`resume_entry_separation`) so this doesn't
silently regress.

## Embeddings

Two backends in `embeddings.py`:
- **Default** — offline, scikit-learn based (hashing vectorizer + character
  n-grams). No model download, works immediately, reasonable at lexical
  matching within a language.
- **Optional** — a multilingual sentence-transformer model. Better semantic
  quality, especially across English/Arabic, but needs a ~1GB download.
  Swap it in with `get_embedder("transformer")`.

Went with the offline one as the default so the demo doesn't depend on a
model download succeeding on whatever free host I deploy it to.

Worth mentioning: my first version of this used a standard TF-IDF
vectorizer, and it had a real bug — it only learns its vocabulary from the
first batch of text it's fit on, so every document ingested afterward was
silently embedded against the wrong vocabulary. Switched to a hashing-based
vectorizer instead, which sidesteps the problem entirely since it doesn't
need to learn a vocabulary at all.

## Arabic support

Diacritics are Unicode combining characters sitting on top of base letters.
Nothing in the pipeline normalizes or strips them, so they survive as long
as everything stays UTF-8 — which it does throughout. Rather than assume
this works, the benchmark suite counts diacritic marks before and after
processing and checks they match.

## Benchmark results

Against the 3 sample docs in `sample_docs/` (English + Arabic, one
structured, one uniform):

- Retrieval recall@3: 5/5 on my labeled test queries
- Avg query latency: ~2-3ms
- Avg ingest time: ~25-30ms/doc
- Arabic diacritics preserved: 441/441

Small test set, mainly there to check correctness, not a real accuracy
number at scale.

## Questions & Assumptions

- PDF parsing assumes real text in the PDF, not a scanned image — no OCR,
  wasn't in scope given the timeline.
- "Intelligently decides" chunking strategy = a documented heuristic, not
  ML. Reasoning above.
- "Understands document content, identifies topics and key concepts" —
  initially this was structural pattern-matching only (headings, paragraph
  shape), not real content understanding, and I flagged that gap honestly
  rather than let polish paper over it. `src/content_analysis.py` now
  closes it for real: it asks the LLM to read each document and extract
  its actual topic, key concepts, and a summary, stored in the SQL table.
  It's genuinely optional, though — no LLM configured means those fields
  come back empty rather than breaking ingestion, same philosophy as the
  RAG answering step below.
- RAG Integration: retrieval is fully built and tested end to end.
  `generate_fn` in `rag.py` is the swap point for the LLM; `src/llm.py`
  gives it three working implementations (Groq, Gemini, Anthropic) and
  picks whichever's configured — set one of `GROQ_API_KEY` (free, no
  card), `GEMINI_API_KEY`, or `ANTHROPIC_API_KEY` and the demo generates
  real answers; without any of them, it still works and just shows
  retrieved chunks instead. Kept it behind that env-var check rather than
  hardcoding a requirement, so the demo doesn't break for a reviewer
  without a key.
- Didn't implement Graph RAG / RAPTOR / hybrid retrieval — task marks these
  optional, prioritized a tested core pipeline given the 3-day window.

## Running with LLM-generated answers

By default the demo shows retrieved chunks only. Two providers work out of
the box — pick whichever you have:

**Gemini (free, no credit card)** — via Google AI Studio:
```bash
export GEMINI_API_KEY=your-key-here
streamlit run demo/app.py
```

**Claude (Anthropic, requires billing set up):**
```bash
export ANTHROPIC_API_KEY=your-key-here
streamlit run demo/app.py
```

`demo/app.py` checks for Gemini first, then Anthropic, and works with
either — no code changes needed to switch.

**If you deploy on Streamlit Community Cloud**, shell env vars won't exist
there — set the same keys under your app's **Settings → Secrets** instead:

```toml
GEMINI_API_KEY = "your-key-here"
```

Never put the actual key in a file inside this repo — `.env` and
`.streamlit/secrets.toml` are already in `.gitignore` for this reason. If a
key is ever wrong, missing, or the provider is briefly unavailable, the
demo falls back to showing retrieved chunks instead of crashing.

## What I'd do next with more time

- Swap in the multilingual embedder — current default noticeably weaker on
  cross-lingual matching (Arabic query → English content) than within one
  language
- OCR fallback for scanned PDFs
- Real memory/scale testing beyond 3 sample docs
