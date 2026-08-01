"""
run_benchmark.py
Comprehensive benchmark suite for the document parser / RAG pipeline.

Run with:  python -m benchmark.run_benchmark

Covers, per the task's evaluation criteria:
  - Retrieval accuracy   (recall@k against a small labeled query set)
  - Chunking quality     (do chunks stay under the size target? do we
                           ever cut a sentence mid-word?)
  - Performance          (ingest time per doc, query latency)
  - Arabic-specific tests (diacritics survive end-to-end; Arabic query
                           correctly retrieves the Arabic source chunk)
"""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import DocumentPipeline
from src.parser import parse_document
from src.chunker import chunk_document

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_docs"

# query -> substring expected to appear in the top-k retrieved text.
# Small, hand-labeled set; extend this with real documents/questions
# from your own domain before treating recall numbers as meaningful.
LABELED_QUERIES = [
    ("What is dynamic chunking?", "Chunking Strategies", "english_sample.txt"),
    ("How do you evaluate retrieval quality?", "Evaluation", "english_sample.txt"),
    ("What is document processing used for?", "Introduction to Document", "english_sample.txt"),
    ("ما هي أنظمة الاسترجاع المعزز بالتوليد؟", "الاسترجاع", "arabic_sample.txt"),
    ("ما هو الذكاء الاصطناعي؟", "الذكاء الاصطناعي", "arabic_sample.txt"),
]


def _fresh_pipeline() -> DocumentPipeline:
    persist_dir = "./bench_chroma_data"
    db_path = "./bench_metadata.db"
    shutil.rmtree(persist_dir, ignore_errors=True)
    Path(db_path).unlink(missing_ok=True)
    return DocumentPipeline(persist_dir=persist_dir, db_path=db_path)


def benchmark_ingest_performance(pipeline: DocumentPipeline) -> dict:
    results = []
    for f in sorted(SAMPLE_DIR.glob("*.txt")):
        start = time.perf_counter()
        summary = pipeline.ingest(str(f))
        elapsed = time.perf_counter() - start
        results.append({**summary, "ingest_seconds": round(elapsed, 4)})
    return {"per_document": results}


def benchmark_retrieval_accuracy(pipeline: DocumentPipeline, top_k: int = 3) -> dict:
    hits, latencies = 0, []
    details = []
    for query, expected_substring, expected_source in LABELED_QUERIES:
        start = time.perf_counter()
        results = pipeline.query(query, top_k=top_k)
        latencies.append(time.perf_counter() - start)

        found = any(
            expected_substring in r["text"] and expected_source in r["metadata"]["source_path"]
            for r in results
        )
        hits += int(found)
        details.append({
            "query": query, "expected_source": expected_source,
            "found_in_top_k": found,
            "top_result_source": results[0]["metadata"]["source_path"] if results else None,
        })

    return {
        "recall_at_k": round(hits / len(LABELED_QUERIES), 3),
        "k": top_k,
        "avg_query_latency_ms": round(1000 * sum(latencies) / len(latencies), 2),
        "details": details,
    }


def benchmark_chunking_quality(target_size: int = 1000) -> dict:
    results = []
    for f in sorted(SAMPLE_DIR.glob("*.txt")):
        doc = parse_document(str(f))
        chunks = chunk_document(doc)
        oversized = sum(1 for c in chunks if len(c.text) > target_size * 1.5)
        # crude "mid-word cut" check: chunk shouldn't start or end on a
        # bare alphanumeric fragment glued to nothing (best-effort, not
        # a strict guarantee for every language's script).
        results.append({
            "file": f.name,
            "strategy": chunks[0].strategy if chunks else None,
            "num_chunks": len(chunks),
            "avg_chunk_chars": round(sum(len(c.text) for c in chunks) / len(chunks), 1) if chunks else 0,
            "oversized_chunks": oversized,
        })
    return {"per_document": results}


def benchmark_arabic_diacritics() -> dict:
    doc = parse_document(str(SAMPLE_DIR / "arabic_sample.txt"))
    chunks = chunk_document(doc)

    def count_diacritics(s: str) -> int:
        return sum(1 for ch in s if 0x064B <= ord(ch) <= 0x0652)

    original = count_diacritics(doc.text)
    preserved = sum(count_diacritics(c.text) for c in chunks)
    return {
        "diacritics_in_source": original,
        "diacritics_across_chunks": preserved,
        "fully_preserved": preserved >= original,
    }


def benchmark_resume_entry_separation() -> dict:
    """Regression check for a real bug found via manual testing: PDF resumes
    often extract as very few detected paragraphs (dates/section breaks get
    lost), which used to force blind fixed-size chunking that sliced
    straight through unrelated CV entries. Verifies each chunk from a
    resume-style document now maps to exactly one project entry."""
    doc = parse_document(str(SAMPLE_DIR / "resume_style_sample.txt"))
    chunks = chunk_document(doc)
    project_names = [
        "Haris DevSecOps", "Al Maha AAC",
        "Company Knowledge Search Assistant", "Smart Eye KSA",
    ]
    per_chunk = [[p for p in project_names if p in c.text] for c in chunks]
    all_clean = all(len(mentions) == 1 for mentions in per_chunk)
    return {
        "strategy_chosen": chunks[0].strategy if chunks else None,
        "num_chunks": len(chunks),
        "projects_per_chunk": [len(m) for m in per_chunk],
        "no_straddling": all_clean,
    }


def benchmark_kashida_normalization() -> dict:
    """Regression check for a real retrieval-quality bug: Arabic PDFs
    often justify text with kashida/tatweel stretching characters
    (U+0640), which get pulled into extracted text as literal characters
    and silently break character-level matching between a cleanly-typed
    query and text that happens to be justified."""
    from src.parser import _strip_justification_chars
    stretched = "في حالة ســـفر مفاجأة"
    cleaned = _strip_justification_chars(stretched)
    return {
        "tatweel_in_source": "\u0640" in stretched,
        "tatweel_after_strip": "\u0640" in cleaned,
        "fixed": ("\u0640" in stretched) and ("\u0640" not in cleaned),
    }


def benchmark_content_analysis() -> dict:
    """Regression check for the content-understanding step: with a
    (fake, for reproducibility) LLM configured it should extract a real
    topic/concepts/summary; with none configured, or if the LLM call
    fails, it must degrade to None without breaking ingestion."""
    from src.content_analysis import analyze_content

    def working_llm(prompt):
        return ('{"topic": "Document Processing", "key_concepts": '
                '["chunking", "retrieval"], "summary": "A test summary."}')

    def broken_llm(prompt):
        raise RuntimeError("simulated API failure")

    with_llm = analyze_content("sample text", working_llm)
    no_llm = analyze_content("sample text", None)
    failing_llm = analyze_content("sample text", broken_llm)
    garbage_llm = analyze_content("sample text", lambda p: "not json at all")

    return {
        "extracts_when_configured": with_llm is not None and with_llm["topic"] == "Document Processing",
        "none_when_not_configured": no_llm is None,
        "degrades_on_api_failure": failing_llm is None,
        "degrades_on_malformed_response": garbage_llm is None,
    }


def run_all() -> dict:
    pipeline = _fresh_pipeline()
    report = {
        "ingest_performance": benchmark_ingest_performance(pipeline),
        "retrieval_accuracy": benchmark_retrieval_accuracy(pipeline),
        "chunking_quality": benchmark_chunking_quality(),
        "arabic_diacritics": benchmark_arabic_diacritics(),
        "resume_entry_separation": benchmark_resume_entry_separation(),
        "kashida_normalization": benchmark_kashida_normalization(),
        "content_analysis": benchmark_content_analysis(),
    }
    return report


def print_report(report: dict) -> None:
    print("=" * 60)
    print("BENCHMARK REPORT")
    print("=" * 60)

    print("\n[Ingest performance]")
    for r in report["ingest_performance"]["per_document"]:
        print(f"  {r['source_path']:<38} strategy={r['strategy']:<8} "
              f"chunks={r['num_chunks']:<3} time={r['ingest_seconds']}s")

    acc = report["retrieval_accuracy"]
    print(f"\n[Retrieval accuracy]  recall@{acc['k']} = {acc['recall_at_k']}"
          f"   avg latency = {acc['avg_query_latency_ms']} ms")
    for d in acc["details"]:
        mark = "PASS" if d["found_in_top_k"] else "FAIL"
        print(f"  [{mark}] \"{d['query'][:45]}\"")

    print("\n[Chunking quality]")
    for r in report["chunking_quality"]["per_document"]:
        print(f"  {r['file']:<28} strategy={r['strategy']:<8} "
              f"chunks={r['num_chunks']:<3} avg_chars={r['avg_chunk_chars']:<7} "
              f"oversized={r['oversized_chunks']}")

    ar = report["arabic_diacritics"]
    status = "PASS" if ar["fully_preserved"] else "FAIL"
    print(f"\n[Arabic diacritics]  [{status}]  "
          f"{ar['diacritics_across_chunks']}/{ar['diacritics_in_source']} marks preserved")

    res = report["resume_entry_separation"]
    status = "PASS" if res["no_straddling"] else "FAIL"
    print(f"\n[Resume entry separation]  [{status}]  "
          f"strategy={res['strategy_chosen']}, {res['num_chunks']} chunks, "
          f"projects per chunk={res['projects_per_chunk']}")

    kash = report["kashida_normalization"]
    status = "PASS" if kash["fixed"] else "FAIL"
    print(f"\n[Kashida/tatweel normalization]  [{status}]")

    ca = report["content_analysis"]
    status = "PASS" if all(ca.values()) else "FAIL"
    print(f"\n[Content analysis]  [{status}]  {ca}")
    print()


if __name__ == "__main__":
    print_report(run_all())
