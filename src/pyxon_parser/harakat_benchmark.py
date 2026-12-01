"""Reproducible Arabic diacritics (harakat) benchmark.

Three parts, all offline (no model requests):

1. **Extraction fidelity.** The vocalized test document exists as TXT, DOCX, DOC and PDF.
   Each file is parsed and compared with the source text from which the files were generated
   (``benchmarks/harakat/reference_ar_vocalized.txt``), using :mod:`pyxon_parser.ocr_eval`.
2. **Storage round trip.** The documents are ingested into an isolated SQLite + embedded
   Qdrant store with fixed and with dynamic chunking. The stores are closed and reopened, as
   on an app restart. Then the benchmark checks:
   - chunk text is unchanged byte for byte;
   - every chunk is a verbatim span of the document, so no mark is lost or moved;
   - no chunk starts with a combining mark or splits a letter from its marks;
   - SQL chunk ids equal the Qdrant point ids;
   - the display and copy text keep every mark.
3. **Diacritic-insensitive retrieval.** Queries are cut mechanically from source sentences
   and issued in three forms:
   - fully vocalized, exactly as in the source;
   - partially vocalized, with shadda only;
   - unvocalized.
   The forms are produced by deterministic mark removal, never by a model. Each form is run
   through dense, sparse, hybrid and hybrid+rerank retrieval and scored with Recall@K and MRR
   against the chunk that contains the span (Recall@1, Recall@3, MRR; Recall@5 is omitted
   because a test document has about five chunks). The report also gives the overlap of the top-5
   results between the three forms.

Provenance: the reference text was written for this project's audit (by an AI assistant) and
the four files were generated from it, so it is an exact reference for *extraction* by
construction. Its vocalization has not been reviewed by a human linguist. The benchmark
measures whether marks survive the pipeline, not whether they are linguistically correct.

Usage::

    python -m pyxon_parser.harakat_benchmark --out benchmarks/harakat/results.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import tempfile
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from .arabic import ARABIC_MARKS, format_arabic_display, normalize_for_display, normalize_for_search
from .models import ChunkStrategy
from .ocr_eval import evaluate_transcription

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "benchmarks" / "harakat" / "reference_ar_vocalized.txt"
TEST_DOCUMENTS = ROOT / "benchmarks" / "audit_2026-12-01" / "test_documents"
FORMATS = ("txt", "docx", "doc", "pdf")
EXTRA_DOCUMENTS = (ROOT / "samples" / "arabic_harakat.txt",)
STRATEGIES = {
    "dense": {"strategy": "dense", "rerank": False},
    "sparse": {"strategy": "sparse", "rerank": False},
    "hybrid": {"strategy": "hybrid", "rerank": False},
    "hybrid_rerank": {"strategy": "hybrid", "rerank": True},
}
# Test documents have about 5 chunks, so Recall@5 would be trivially 1.0 and is not reported.
KS = (1, 3)
SMALL_CHUNK_CHARS = 220
MIN_CHUNKS_FOR_RETRIEVAL = 3

_MARK = re.compile(f"[{ARABIC_MARKS}]")
_SHADDA = "ّ"
_TABLE_DELIMITER = re.compile(r"\s*\|\s*")


def _comparable(text: str) -> str:
    """Table-cell delimiters differ between formats (`` | `` in TXT, cells elsewhere);
    they are layout, not text content, so they are removed before scoring."""
    return _TABLE_DELIMITER.sub(" ", text)


def query_forms(span: str) -> dict[str, str]:
    """Full / shadda-only / unvocalized forms of one source span (deterministic)."""
    full = normalize_for_display(span)
    partial = "".join(char for char in full if not _MARK.fullmatch(char) or char == _SHADDA)
    return {"full": full, "partial": partial, "none": _MARK.sub("", full)}


# ------------------------------------------------------------------ 1. extraction
def extraction_fidelity(reference: str) -> dict[str, Any]:
    from .parsers import DocumentParser

    parser = DocumentParser()
    rows: dict[str, Any] = {}
    for fmt in FORMATS:
        path = TEST_DOCUMENTS / f"ar_vocalized.{fmt}"
        try:
            text = parser.parse(path.name, path.read_bytes()).text
        except Exception as error:  # noqa: BLE001 - recorded, never scored
            rows[fmt] = {"error": f"{type(error).__name__}: {error}"}
            continue
        metrics = evaluate_transcription(_comparable(reference), _comparable(text))
        metrics["reference_marks"] = float(len(_MARK.findall(normalize_for_display(reference))))
        metrics["extracted_marks"] = float(len(_MARK.findall(normalize_for_display(text))))
        rows[fmt] = {key: round(value, 6) for key, value in metrics.items()}
    return rows


# ------------------------------------------------------------------ 2. round trip
def _grapheme_issues(chunk_text: str, document_text: str) -> list[str]:
    """Boundary defects of one chunk. Whitespace is collapsed on both sides first: the
    chunker may join sentences with a line break where the document has a space."""
    issues = []
    stripped = " ".join(chunk_text.split())
    document_text = " ".join(document_text.split())
    if stripped and _MARK.fullmatch(stripped[0]):
        issues.append("starts_with_combining_mark")
    start = document_text.find(stripped)
    if start < 0:
        issues.append("not_a_verbatim_span")
    else:
        end = start + len(stripped)
        if end < len(document_text) and _MARK.fullmatch(document_text[end]):
            issues.append("marks_cut_from_last_letter")
    return issues


def _open_stores(workdir: Path, dimension: int):
    from .storage import SQLStore, VectorStore

    previous = {key: os.environ.get(key) for key in ("QDRANT_PATH", "QDRANT_URL")}
    os.environ["QDRANT_PATH"] = str(workdir / "qdrant")
    os.environ.pop("QDRANT_URL", None)
    try:
        return SQLStore(workdir / "harakat.db"), VectorStore(dimension)
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _documents() -> list[Path]:
    return [TEST_DOCUMENTS / f"ar_vocalized.{fmt}" for fmt in FORMATS] + list(EXTRA_DOCUMENTS)


def round_trip(embedder, reference: str, workdir: Path) -> dict[str, Any]:
    from .analysis import ContentAnalyzer
    from .chunking import IntelligentChunker
    from .parsers import DocumentParser
    from .pipeline import DocumentPipeline
    from .rag_benchmark import ForcedStrategyAnalyzer
    from .semantic import SemanticAnalyzer

    report: dict[str, Any] = {}
    for strategy in (ChunkStrategy.FIXED, ChunkStrategy.DYNAMIC):
        store_dir = workdir / strategy.value
        store_dir.mkdir(parents=True, exist_ok=True)
        sql, vectors = _open_stores(store_dir, embedder.dimension)
        pipeline = DocumentPipeline(
            analyzer=ForcedStrategyAnalyzer(ContentAnalyzer(), strategy),
            embedder=embedder,
            sql=sql,
            vectors=vectors,
            semantic_analyzer=SemanticAnalyzer(model=""),
            # Small chunks so every test document spans several chunks: chunk boundaries
            # are exercised and retrieval is not trivially solved by a single chunk.
            chunker=IntelligentChunker(
                target_chars=SMALL_CHUNK_CHARS, overlap_chars=40, min_chars=80
            ),
        )
        before: dict[str, dict[str, str]] = {}
        texts: dict[str, str] = {}
        names: dict[str, str] = {}
        for path in _documents():
            content = path.read_bytes()
            result = pipeline.ingest(path.name, content)
            names[result.document_id] = path.name
            texts[result.document_id] = normalize_for_display(
                DocumentParser().parse(path.name, content).text
            )
            before[result.document_id] = {
                str(row["id"]): str(row["text"]) for row in sql.document_chunks(result.document_id)
            }
        vectors.client.close()  # simulate an application restart
        sql, vectors = _open_stores(store_dir, embedder.dimension)
        pipeline = DocumentPipeline(
            embedder=embedder,
            sql=sql,
            vectors=vectors,
            semantic_analyzer=SemanticAnalyzer(model=""),
        )

        per_document = {}
        for document_id, chunks_before in before.items():
            rows = sql.document_chunks(document_id)
            after = {str(row["id"]): str(row["text"]) for row in rows}
            issues = Counter()
            display_ok = copy_ok = 0
            for text in after.values():
                for issue in _grapheme_issues(normalize_for_display(text), texts[document_id]):
                    issues[issue] += 1
                display = format_arabic_display(text, "source")
                copy_text = display  # the UI copies exactly the rendered st.code text
                canonical_marks = Counter(_MARK.findall(normalize_for_display(text)))
                display_ok += Counter(_MARK.findall(display)) == canonical_marks
                copy_ok += Counter(_MARK.findall(copy_text)) == canonical_marks
            points = vectors.point_ids(document_id)
            per_document[names[document_id]] = {
                "chunks": len(after),
                "text_unchanged_after_restart": after == chunks_before,
                "sha256_after_restart": hashlib.sha256(
                    "\x1e".join(after[key] for key in sorted(after)).encode()
                ).hexdigest()[:16],
                "sql_qdrant_ids_equal": points == set(after),
                "nfc_stable": all(
                    unicodedata.normalize("NFC", normalize_for_display(t))
                    == normalize_for_display(t)
                    for t in after.values()
                ),
                "grapheme_issues": dict(issues),
                "display_keeps_all_marks": display_ok == len(after),
                "copy_keeps_all_marks": copy_ok == len(after),
                "marks_in_document": len(_MARK.findall(texts[document_id])),
            }
        report[strategy.value] = {
            "documents": per_document,
            "retrieval": diacritic_retrieval(pipeline, reference, names),
        }
        vectors.client.close()
    return report


# ------------------------------------------------------------------ 3. retrieval
def reference_spans(reference: str, words: int = 5) -> list[str]:
    """The first ``words`` words of every prose clause of the reference (split at Arabic
    and Latin sentence punctuation). Headings and table cells are too short to qualify."""
    spans = []
    for clause in re.split(r"[.!؟?؛،:«»]", reference):
        tokens = clause.split()
        if len(tokens) >= words:
            spans.append(" ".join(tokens[:words]))
    return spans


def _relevant(span: str, chunks: list[dict]) -> set[str]:
    needle = normalize_for_search(span)
    return {c["id"] for c in chunks if needle in normalize_for_search(c["text"])}


def diacritic_retrieval(pipeline, reference: str, names: dict[str, str]) -> dict[str, Any]:
    spans = reference_spans(reference)
    targets = [doc for doc, name in names.items() if name.startswith("ar_vocalized.")]
    rows = []
    for document_id in targets:
        chunks = [
            {"id": str(r["id"]), "text": str(r["text"])}
            for r in pipeline.sql.document_chunks(document_id)
        ]
        if len(chunks) < MIN_CHUNKS_FOR_RETRIEVAL:
            continue  # a 1-2 chunk document would inflate every retrieval score
        for span in spans:
            relevant = _relevant(span, chunks)
            if not relevant:
                continue
            forms = query_forms(span)
            for name, options in STRATEGIES.items():
                ranked_by_form = {}
                for form, query in forms.items():
                    started = time.perf_counter()
                    results = pipeline.search(query, limit=5, document_id=document_id, **options)
                    ranked = [r.chunk_id for r in results]
                    ranked_by_form[form] = ranked
                    first = next((i + 1 for i, cid in enumerate(ranked) if cid in relevant), None)
                    rows.append(
                        {
                            "document": names[document_id],
                            "strategy": name,
                            "form": form,
                            "rr": 1.0 / first if first else 0.0,
                            **{f"recall@{k}": float(bool(set(ranked[:k]) & relevant)) for k in KS},
                            "ms": (time.perf_counter() - started) * 1000,
                        }
                    )
                full = set(ranked_by_form["full"])
                for form in ("partial", "none"):
                    other = set(ranked_by_form[form])
                    rows.append(
                        {
                            "strategy": name,
                            "overlap_with_full": form,
                            "jaccard@5": len(full & other) / len(full | other)
                            if full | other
                            else 1.0,
                        }
                    )
    summary: dict[str, Any] = {
        "queries_per_form": sum(
            1 for r in rows if r.get("form") == "full" and r.get("strategy") == "dense"
        ),
        "spans": len(spans),
        "documents_scored": sorted({r["document"] for r in rows if "document" in r}),
    }
    for name in STRATEGIES:
        summary[name] = {}
        for form in ("full", "partial", "none"):
            subset = [r for r in rows if r.get("strategy") == name and r.get("form") == form]
            if subset:
                summary[name][form] = {
                    "mrr": round(statistics.fmean(r["rr"] for r in subset), 4),
                    **{
                        f"recall@{k}": round(statistics.fmean(r[f"recall@{k}"] for r in subset), 4)
                        for k in KS
                    },
                    "median_ms": round(statistics.median(r["ms"] for r in subset), 1),
                    "n": len(subset),
                }
            overlaps = [
                r["jaccard@5"]
                for r in rows
                if r.get("strategy") == name and r.get("overlap_with_full") == form
            ]
            if overlaps:
                summary[name][f"top5_jaccard_full_vs_{form}"] = round(statistics.fmean(overlaps), 4)
    return summary


# ------------------------------------------------------------------ book variants
# The three forms of the example question supplied with the task. They are user-provided
# inputs, not generated here; the rabbit book itself is not redistributed (copyright).
BOOK_QUERY_VARIANTS = {
    "full": "كَيْفَ تَمَكَّنَ الْأَرْنَبُ مِنَ النَّجَاةِ؟",
    "partial": "كيف تمكّن الأرنب من النّجاة؟",
    "none": "كيف تمكن الأرنب من النجاة؟",
}


def book_variant_consistency(book: Path, embedder, workdir: Path) -> dict[str, Any]:
    """Run the three forms of the example question against one book. There are no
    relevance labels here, so the report shows agreement between the forms: the
    Jaccard overlap of the top-5 chunks and whether the top-1 chunk is the same."""
    from .pipeline import DocumentPipeline
    from .semantic import SemanticAnalyzer

    sql, vectors = _open_stores(workdir / "book", embedder.dimension)
    pipeline = DocumentPipeline(
        embedder=embedder, sql=sql, vectors=vectors, semantic_analyzer=SemanticAnalyzer(model="")
    )
    result = pipeline.ingest(book.name, book.read_bytes())
    report: dict[str, Any] = {"book": book.name, "chunks": result.chunks_created}
    for name, options in STRATEGIES.items():
        ranked = {
            form: [
                r.chunk_id
                for r in pipeline.search(query, limit=5, document_id=result.document_id, **options)
            ]
            for form, query in BOOK_QUERY_VARIANTS.items()
        }
        full = set(ranked["full"])
        report[name] = {
            **{
                f"top5_jaccard_full_vs_{form}": round(
                    len(full & set(ranked[form])) / max(len(full | set(ranked[form])), 1), 4
                )
                for form in ("partial", "none")
            },
            "same_top1_all_forms": len({tuple(r[:1]) for r in ranked.values()}) == 1,
        }
    vectors.client.close()
    return report


# ------------------------------------------------------------------ CLI
def run(out: Path, embedder=None, book: Path | None = None) -> dict[str, Any]:
    reference = REFERENCE.read_text(encoding="utf-8")
    if embedder is None:
        from .embeddings import MultilingualEmbedder

        embedder = MultilingualEmbedder()
    with tempfile.TemporaryDirectory(
        prefix="pyxon_harakat_", ignore_cleanup_errors=True
    ) as workdir:
        report = {
            "reference": {
                "file": str(REFERENCE.relative_to(ROOT)).replace("\\", "/"),
                "provenance": (
                    "source text of the generated test documents (reference by construction "
                    "for extraction); written by an AI assistant, vocalization not reviewed "
                    "by a human linguist"
                ),
                "characters": len(reference),
                "marks": len(_MARK.findall(normalize_for_display(reference))),
            },
            "embedding_model": getattr(embedder, "model_name", type(embedder).__name__),
            "extraction": extraction_fidelity(reference),
            "round_trip": round_trip(embedder, reference, Path(workdir)),
        }
        if book is not None:
            report["book_query_variants"] = book_variant_consistency(book, embedder, Path(workdir))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "benchmarks/harakat/results.json")
    parser.add_argument(
        "--book", type=Path, default=None, help="optional PDF for the example-question variants"
    )
    args = parser.parse_args()
    report = run(args.out, book=args.book)
    for fmt, row in report["extraction"].items():
        print(
            fmt,
            {
                k: row.get(k)
                for k in ("cer_with_diacritics", "der", "mark_f1", "misattached_marks", "error")
            },
        )
    for strategy, block in report["round_trip"].items():
        print(strategy, json.dumps(block["retrieval"], ensure_ascii=False))
    if "book_query_variants" in report:
        print(json.dumps(report["book_query_variants"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
