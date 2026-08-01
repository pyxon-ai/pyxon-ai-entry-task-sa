"""
demo/app.py
Minimal interactive demo: upload a PDF / DOCX / TXT (Arabic or English,
diacritics included), watch it get parsed + auto-chunked, then query it.

Run locally with:   streamlit run demo/app.py
Deploy for free on Streamlit Community Cloud by pointing it at your
GitHub fork + this file path -- no separate server to manage.
"""

import hashlib
import os
import re
import sys
import tempfile
import uuid
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Streamlit Community Cloud injects secrets via st.secrets, not the OS
# environment. Bridge the two so the same key names work whether you're
# running locally (`export GROQ_API_KEY=...`) or deployed (set it under
# the app's Secrets in the Streamlit Cloud dashboard). Note: st.secrets
# raises StreamlitSecretNotFoundError (not just a falsy result) when no
# secrets.toml exists anywhere at all -- exactly the case for a local
# setup using only the env var -- so this has to be guarded with
# try/except, not just an `in` check.
try:
    for _key in ("GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY"):
        if _key in st.secrets and not os.environ.get(_key):
            os.environ[_key] = st.secrets[_key]
except Exception:
    pass  # no secrets.toml at all -- fine, we'll rely on env vars directly

from src.pipeline import DocumentPipeline
from src.rag import RagQueryEngine
from src.llm import get_default_generate_fn, is_llm_configured

st.set_page_config(page_title="Pyxon AI Document Parser", layout="wide")

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")

# ---------------------------------------------------------------------------
# Field Index -- visual system
# Grounded in what this tool actually does: turning documents into
# structured, searchable records. Styled after an archival index-card
# system rather than a generic dashboard -- record numbers, hairline
# rules, stamped status labels. Palette and type are applied narrowly to
# custom-rendered elements below; base colors come from .streamlit/
# config.toml, which is the more reliable place to set them.
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600;700&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Sans+Arabic:wght@400;500;600&display=swap');

    :root {
    --ink: #0B0B14;
    --panel: #14141F;
    --parchment: #EDEBF5;
    --brass: #8C7BF0;
    --stamp: #5B4FC4;
    --rule: rgba(140, 123, 240, 0.24);
}

    h1, h2, h3 { font-family: 'IBM Plex Mono', monospace !important; letter-spacing: 0.01em; }

    .fi-eyebrow {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.72rem;
        letter-spacing: 0.22em;
        text-transform: uppercase;
        color: var(--brass);
        margin-bottom: 0.35rem;
    }
    .fi-title {
        font-family: 'IBM Plex Mono', monospace;
        font-weight: 700;
        font-size: 1.9rem;
        color: var(--parchment);
        border-bottom: 2px solid var(--brass);
        padding-bottom: 0.65rem;
        margin-bottom: 0.3rem;
    }
    .fi-sub {
        font-family: 'IBM Plex Sans', sans-serif;
        color: #A9A196;
        font-size: 0.95rem;
        margin-bottom: 1.6rem;
    }
    .fi-stepline {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.85rem;
        display: flex;
        gap: 0.6rem;
        padding: 0.5rem 0;
        border-bottom: 1px solid var(--rule);
        color: var(--parchment);
    }
    .fi-stepline:last-child { border-bottom: none; }
    .fi-stepnum { color: var(--brass); font-weight: 700; min-width: 1.4rem; }

    .fi-record-body {
        font-family: 'IBM Plex Sans', sans-serif;
        line-height: 1.7;
        color: var(--parchment);
    }
    .fi-record-body[dir="rtl"] {
        font-family: 'IBM Plex Sans Arabic', 'Noto Naskh Arabic', Tahoma, sans-serif;
        line-height: 2;
        text-align: right;
    }

    [data-testid="stAlert"] {
        border-radius: 2px !important;
        border: 1px solid var(--rule) !important;
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.85rem !important;
    }
    [data-testid="stExpander"] {
        border: 1px solid var(--rule) !important;
        border-top: 2px solid var(--brass) !important;
        border-radius: 3px !important;
    }
    [data-testid="stExpander"] summary {
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.82rem !important;
    }
    [data-testid="stFileUploaderDropzone"] {
        border: 1px dashed var(--rule) !important;
        border-radius: 3px !important;
    }
    [data-testid="stSidebar"] { border-right: 1px solid var(--rule); }
    </style>
    """,
    unsafe_allow_html=True,
)


def is_mostly_arabic(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    arabic = sum(1 for c in letters if _ARABIC_RE.match(c))
    return arabic / len(letters) > 0.4


def _active_provider_label() -> str:
    if os.environ.get("GROQ_API_KEY"):
        return "Groq (Llama)"
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return "Gemini"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "Claude"
    return "the configured model"


def render_chunk(text: str):
    direction = "rtl" if is_mostly_arabic(text) else "ltr"
    st.markdown(
        f'<div class="fi-record-body" dir="{direction}">{text}</div>',
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_pipeline(session_id: str) -> DocumentPipeline:
    # Isolate storage per browser session so concurrent demo visitors
    # don't share (or clobber) each other's ingested documents.
    workdir = Path(tempfile.gettempdir()) / f"pyxon-demo-{session_id}"
    workdir.mkdir(parents=True, exist_ok=True)
    generate_fn = get_default_generate_fn() if is_llm_configured() else None
    return DocumentPipeline(
        persist_dir=str(workdir / "chroma_data"),
        db_path=str(workdir / "metadata.db"),
        generate_fn=generate_fn,
    )


@st.cache_resource
def get_rag_engine(session_id: str) -> RagQueryEngine:
    pipeline = get_pipeline(session_id)
    return RagQueryEngine(pipeline, generate_fn=pipeline.generate_fn)


if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

pipeline = get_pipeline(st.session_state.session_id)
rag_engine = get_rag_engine(st.session_state.session_id)

st.markdown('<div class="fi-eyebrow">Pyxon AI &middot; Entry Task</div>', unsafe_allow_html=True)
st.markdown('<div class="fi-title">Document Parser &amp; Retrieval Index</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="fi-sub">Upload a PDF, DOCX, or TXT file (English or Arabic, '
    'diacritics fully supported), then ask a question about it below.</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("How it works")
    steps = [
        ("Parse", "the file into paragraphs"),
        ("Decide", "fixed vs. dynamic chunking, based on detected headings and paragraph-length variance"),
        ("Embed", "each chunk and store it in a vector DB (semantic search) and a SQL DB (structured metadata)"),
        ("Retrieve", "the most relevant chunks for your question"),
    ]
    step_html = "".join(
        f'<div class="fi-stepline"><span class="fi-stepnum">{i:02d}</span>'
        f'<span><strong>{verb}</strong> {rest}</span></div>'
        for i, (verb, rest) in enumerate(steps, start=1)
    )
    st.markdown(step_html, unsafe_allow_html=True)

    stats = pipeline.sql_store.stats()
    st.divider()
    st.metric("Documents ingested this session", stats["num_documents"])
    st.metric("Chunks indexed this session", stats["num_chunks"])
    st.divider()
    if os.environ.get("GROQ_API_KEY"):
        st.success("STATUS · CONNECTED — GROQ (LLAMA)")
    elif os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        st.success("STATUS · CONNECTED — GEMINI")
    elif os.environ.get("ANTHROPIC_API_KEY"):
        st.success("STATUS · CONNECTED — CLAUDE")
    else:
        st.info(
            "STATUS · RETRIEVAL ONLY — set GROQ_API_KEY (free, no card) "
            "to enable full generated answers."
        )

uploaded = st.file_uploader("Upload a document", type=["pdf", "docx", "txt"])

# Streamlit reruns this whole script on every interaction (typing in the
# query box, moving the slider, etc.), and the file uploader keeps holding
# the same file across those reruns. Without tracking what's already been
# processed, every rerun would re-ingest the same file as if it were new --
# which is exactly the duplicate-chunks bug this block fixes.
if "ingested_files" not in st.session_state:
    st.session_state.ingested_files = {}  # content hash -> ingest summary

if uploaded is not None:
    file_hash = hashlib.md5(uploaded.getvalue()).hexdigest()[:12]

    if file_hash in st.session_state.ingested_files:
        summary = st.session_state.ingested_files[file_hash]
        st.info(
            f"`{uploaded.name}` is already indexed this session "
            f"({summary['num_chunks']} chunks, {summary['strategy']} chunking) "
            f"— not re-processing it."
        )
    else:
        workdir = Path(tempfile.gettempdir()) / f"pyxon-demo-{st.session_state.session_id}" / "uploads"
        workdir.mkdir(parents=True, exist_ok=True)
        # Keep the real filename in the stored path (hash-prefixed only to
        # avoid collisions) so retrieved chunks show something meaningful
        # instead of a random tmpXXXXXX name.
        dest_path = workdir / f"{file_hash}_{uploaded.name}"
        dest_path.write_bytes(uploaded.getvalue())

        with st.spinner("Parsing and chunking..."):
            summary = pipeline.ingest(str(dest_path))

        if summary.get("num_chunks", 0) == 0:
            st.warning(summary.get("warning", "No text could be extracted from this file."))
        else:
            st.session_state.ingested_files[file_hash] = summary
            st.success(
                f"Indexed **{summary['num_chunks']} chunks** from `{uploaded.name}` "
                f"using **{summary['strategy']}** chunking "
                f"({summary['num_paragraphs']} paragraphs detected)."
            )
            analysis = summary.get("content_analysis")
            if analysis:
                st.markdown('<div class="fi-eyebrow">Content Analysis</div>', unsafe_allow_html=True)
                st.markdown(f"**Topic:** {analysis['topic']}")
                if analysis["key_concepts"]:
                    tags = "  ".join(f"`{c}`" for c in analysis["key_concepts"])
                    st.markdown(f"**Key concepts:** {tags}")
                if analysis["summary"]:
                    st.markdown(f"**Summary:** {analysis['summary']}")

st.divider()
st.subheader("Ask a question")
query = st.text_input(
    "Question (English or Arabic)",
    placeholder="e.g. What is dynamic chunking? / ما هو التقطيع الديناميكي؟",
)
top_k = st.slider("Number of chunks to retrieve", 1, 10, 3)

if query:
    if pipeline.sql_store.stats()["num_chunks"] == 0:
        st.info("Upload a document above first.")
    else:
        with st.spinner("Retrieving..." if not is_llm_configured() else "Retrieving and generating an answer..."):
            result = rag_engine.answer(query, top_k=top_k)

        if result["answer"] is not None:
            st.markdown('<div class="fi-eyebrow">Answer</div>', unsafe_allow_html=True)
            direction = "rtl" if is_mostly_arabic(result["answer"]) else "ltr"
            st.markdown(
                f'<div class="fi-record-body" dir="{direction}">{result["answer"]}</div>',
                unsafe_allow_html=True,
            )
            st.caption(f"Generated by {_active_provider_label()} from the retrieved chunks below.")
        else:
            st.info(result["note"])

        st.markdown(
            f'<div class="fi-eyebrow">Top {len(result["context_chunks"])} Matching Records</div>',
            unsafe_allow_html=True,
        )
        for i, r in enumerate(result["context_chunks"], start=1):
            src = Path(r["metadata"]["source_path"]).name
            label = f"REC. {i:03d}  ·  {src}  ·  DIST {r['distance']:.3f}"
            with st.expander(label, expanded=(i == 1 and result["answer"] is None)):
                render_chunk(r["text"])

st.divider()
with st.expander("Documents indexed this session"):
    docs = pipeline.sql_store.get_documents()
    if not docs:
        st.write("None yet.")
    for d in docs:
        st.write(
            f"**{Path(d['source_path']).name}** — {d['file_type']}, "
            f"{d['strategy']} strategy, {d['num_chunks']} chunks"
        )
        if d.get("topic"):
            st.caption(f"Topic: {d['topic']}")
            if d.get("summary"):
                st.caption(d["summary"])
