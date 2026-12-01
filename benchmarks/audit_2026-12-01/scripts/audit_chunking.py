# ruff: noqa: E501, B007 - one-off audit harness (see benchmarks/audit_2026-12-01/README.md)
"""Chunking audit: automatic selection per scenario + forced fixed vs dynamic comparison.

Usage: python audit_chunking.py <audit_dir> <out_json>
All parsing/chunking is in memory; no store is written.
"""

import json
import re
import statistics as st
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
from docx import Document  # noqa: E402

from pyxon_parser.analysis import ContentAnalyzer  # noqa: E402
from pyxon_parser.arabic import normalize_for_search  # noqa: E402
from pyxon_parser.chunking import IntelligentChunker  # noqa: E402
from pyxon_parser.embeddings import MultilingualEmbedder  # noqa: E402
from pyxon_parser.models import ChunkStrategy  # noqa: E402
from pyxon_parser.parsers import DocumentParser  # noqa: E402

A = Path(sys.argv[1])
out = Path(sys.argv[2])
SENT = re.compile(r"(?<=[.!?؟؛…])\s+")
END = tuple(".!?؟؛…:»\"')")

# Mixed-content scenario: six unrelated held-out texts as sections of one document.
corpus = sorted(Path("benchmarks/corpus").glob("*.txt"))
sections = [(p.stem, p.read_text(encoding="utf-8").strip()) for p in corpus]
mixed_txt = "\n\n".join(
    f"Section {i + 1}: {stem}\n\n{text}" for i, (stem, text) in enumerate(sections)
)
(A / "scenario").mkdir(exist_ok=True)
(A / "scenario" / "mixed_sections.txt").write_text(mixed_txt, encoding="utf-8")
doc = Document()
for i, (stem, text) in enumerate(sections):
    doc.add_heading(f"Section {i + 1}: {stem}", level=1)
    for para in text.split("\n\n"):
        doc.add_paragraph(para.strip())
doc.save(A / "scenario" / "mixed_sections.docx")
topic_of_sentence = {}
for stem, text in sections:
    for s in SENT.split(text):
        key = normalize_for_search(s)[:60]
        if len(key) > 20:
            topic_of_sentence[key] = stem

SCENARIOS = [
    ("Uniform structured report (TXT)", A / "docs/report_uniform.txt", "fixed"),
    ("Uniform structured report (DOCX)", A / "docs/report_uniform.docx", "fixed"),
    ("Repetitive form (TXT)", A / "docs/form_repetitive.txt", "fixed"),
    ("Repetitive form (PDF)", A / "docs/form_repetitive.pdf", "fixed"),
    ("Literary book with chapters - rabbit (PDF)", A / "pdfs/reg_rabbit.pdf", "dynamic"),
    ("Literary book with chapters - king (PDF)", A / "pdfs/reg_king.pdf", "dynamic"),
    ("Vocalized story with chapters (DOCX)", A / "docs/ar_vocalized.docx", "dynamic"),
    ("Vocalized story with chapters (TXT)", A / "docs/ar_vocalized.txt", "dynamic"),
    ("Vocalized story with chapters (Word PDF)", A / "docs/ar_vocalized.pdf", "dynamic"),
    ("Technical document with sections (DOCX)", A / "docs/en_technical.docx", "dynamic"),
    ("Technical document with sections (Word PDF)", A / "docs/en_technical.pdf", "dynamic"),
    ("Scientific article (DOCX)", A / "docs/en_scientific.docx", "dynamic"),
    ("Scientific article (TXT)", A / "docs/en_scientific.txt", "dynamic"),
    ("Scientific article (Word PDF)", A / "docs/en_scientific.pdf", "dynamic"),
    ("Mixed-content document, 6 topics (TXT)", A / "scenario/mixed_sections.txt", "dynamic"),
    ("Mixed-content document, 6 topics (DOCX)", A / "scenario/mixed_sections.docx", "dynamic"),
    ("Slide deck lecture (PDF)", A / "pdfs/en_lecture7.pdf", "dynamic"),
]

parser = DocumentParser()
analyzer = ContentAnalyzer()
chunker = IntelligentChunker()
embedder = MultilingualEmbedder()


def words(text):
    return normalize_for_search(text).split()


def coherence(chunks):
    """Mean cosine of adjacent sentences inside chunks vs across chunk boundaries."""
    inside, across = [], []
    prev_last = None
    for chunk in chunks:
        sents = [s for s in SENT.split(chunk.text) if len(s.strip()) > 15]
        if not sents:
            continue
        vecs = embedder.documents(sents)
        for a, b in zip(vecs, vecs[1:], strict=False):
            inside.append(float(np.dot(a, b)))
        if prev_last is not None:
            across.append(float(np.dot(prev_last, vecs[0])))
        prev_last = vecs[-1]
    return (
        round(st.mean(inside), 3) if inside else None,
        round(st.mean(across), 3) if across else None,
    )


def evaluate(document, analysis, strategy):
    forced = replace(analysis, strategy=strategy)
    chunks = chunker.chunk("audit", document, forced)
    sizes = [len(c.text) for c in chunks]
    body_words = []
    for b in document.blocks:
        body_words += words(b.text)
    chunk_words = []
    for c in chunks:
        chunk_words += words(c.text)
    src = set(body_words)
    covered = len(src & set(chunk_words)) / len(src) if src else None
    dup = (len(chunk_words) - len(body_words)) / len(body_words) if body_words else None
    complete = sum(c.text.rstrip().endswith(END) for c in chunks) / len(chunks)
    broken = 0
    for c in chunks:
        for span in c.metadata["source_spans"][:1]:
            block = next((b for b in document.blocks if b.order == span.get("block_order")), None)
            if block is None or span["field"] != "block_text":
                continue
            s = span["start"]
            if 0 < s < len(block.text) and block.text[s - 1].isalpha() and block.text[s].isalpha():
                broken += 1
    sections = sum(1 for c in chunks if c.section)
    topics_mixed = None
    if topic_of_sentence:
        mixed = 0
        for c in chunks:
            found = {
                topic_of_sentence[k]
                for s in SENT.split(c.text)
                if (k := normalize_for_search(s)[:60]) in topic_of_sentence
            }
            mixed += len(found) > 1
        topics_mixed = mixed
    inside, across = coherence(chunks)
    return {
        "chunks": len(chunks),
        "size_min": min(sizes),
        "size_median": int(st.median(sizes)),
        "size_max": max(sizes),
        "under_min_chars": sum(s < chunker.min_chars for s in sizes),
        "over_1.2x_target": sum(s > chunker.target_chars * 1.2 for s in sizes),
        "vocabulary_coverage": round(covered, 4) if covered is not None else None,
        "duplication_ratio": round(dup, 3) if dup is not None else None,
        "ends_on_sentence": round(complete, 3),
        "broken_word_starts": broken,
        "chunks_with_section_label": sections,
        "chunks_mixing_topics": topics_mixed,
        "coherence_inside": inside,
        "coherence_across_boundary": across,
    }


rows = []
for label, path, expected in SCENARIOS:
    document = parser.parse(path.name, path.read_bytes())
    analysis = analyzer.analyze(document)
    is_mixed = "Mixed-content" in label
    global_topics = topic_of_sentence if is_mixed else {}
    saved = dict(topic_of_sentence)
    if not is_mixed:
        topic_of_sentence.clear()
    row = {
        "scenario": label,
        "file": path.name,
        "blocks": len(document.blocks),
        "headings": analysis.heading_count,
        "length_cv": round(analysis.length_variation, 2),
        "tables": sum(b.kind == "table" for b in document.blocks),
        "expected": expected,
        "selected": analysis.strategy.value,
        "reasons": list(analysis.reasons),
        "fixed": evaluate(document, analysis, ChunkStrategy.FIXED),
        "dynamic": evaluate(document, analysis, ChunkStrategy.DYNAMIC),
    }
    topic_of_sentence.update(saved)
    rows.append(row)
    print(json.dumps(row, ensure_ascii=False)[:600], flush=True)

out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
