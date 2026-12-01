"""Performance, memory, scalability and chunk-coherence benchmark in an isolated store.

The workload grows step by step: one document, then every bundled sample and held-out
corpus file (TXT/DOCX/PDF, plus DOC when antiword is installed), then synthetic reports
until the vector count reaches each target. After every step it records ingestion
throughput, process RSS (current and sampled peak, embedding model included), store
sizes on disk, retrieval latency (p50/p95 for dense, sparse and hybrid+rerank) and
chunk-coherence statistics.

It never touches the application's configured databases: SQLite and Qdrant live in a
temporary directory and the semantic LLM is disabled, so no paid API is called.

Usage::

    python -m pyxon_parser.scale_benchmark --output benchmarks/scale_results.json \\
        --targets 500,1000,2000

Synthetic documents are built by sampling sentences from the repository's own corpus
(seeded per document), so they are reproducible but are not natural text; they measure
scale behaviour, not retrieval quality.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import re
import shutil
import statistics
import tempfile
import time
from pathlib import Path

from .benchmark import RssPeak, chunk_boundary_score, process_rss_mb

CORPUS_DIR = Path("benchmarks/corpus")
SAMPLES_DIR = Path("samples")
SUPPORTED = {".txt", ".docx", ".pdf", ".doc"}

QUERIES = (
    "ما الفكرة الرئيسية في النص؟",
    "ما الذي اشتراه سليم؟",
    "كيف تعمل محطة تحلية المياه؟",
    "ما هي حدود معدل الطلبات؟",
    "متى يجب غسل الأغشية؟",
    "ري النخيل بالتنقيط",
    "الكسور العشرية في الدرس",
    "What is the default retention period?",
    "How long can equipment be borrowed?",
    "rate limit per API key",
    "Why did the consumer stall?",
    "refund policy for payments",
    "retrieval augmented generation",
    "semantic chunking strategy",
    "telescope observation schedule",
    "سياسة الاسترجاع",
    "warehouse dispatch time",
    "النجوم والكتاب",
    "hybrid search ranking",
    "مصادر الطاقة المتجددة",
)


def _latency(pipeline, strategy: str, rerank: bool) -> dict:
    times = []
    for query in QUERIES:
        started = time.perf_counter()
        pipeline.search(query, limit=5, strategy=strategy, rerank=rerank)
        times.append((time.perf_counter() - started) * 1000)
    times.sort()
    return {
        "p50_ms": round(statistics.median(times), 1),
        "p95_ms": round(times[round(0.95 * (len(times) - 1))], 1),
        "mean_ms": round(statistics.fmean(times), 1),
    }


def _dir_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    size = sum(item.stat().st_size for item in path.rglob("*") if item.is_file())
    return round(size / (1024 * 1024), 2)


def _round(value: float | None, digits: int = 1) -> float | None:
    return None if value is None else round(value, digits)


def chunk_coherence(texts: list[str], min_chars: int) -> dict:
    """Observable chunk-shape signals (not a semantic-quality claim)."""
    if not texts:
        return {"chunks": 0}
    lengths = sorted(len(text) for text in texts)
    return {
        "chunks": len(texts),
        "boundary_score": round(chunk_boundary_score(texts), 3),
        "mean_chars": round(statistics.fmean(lengths)),
        "p10_chars": lengths[int(0.1 * (len(lengths) - 1))],
        "p90_chars": lengths[int(0.9 * (len(lengths) - 1))],
        "fragment_ratio": round(sum(n < min_chars for n in lengths) / len(lengths), 3),
    }


def _real_documents() -> list[tuple[str, bytes]]:
    files = sorted(
        path
        for folder in (SAMPLES_DIR, CORPUS_DIR)
        if folder.exists()
        for path in folder.iterdir()
        if path.suffix.lower() in SUPPORTED
    )
    if not shutil.which("antiword"):
        files = [path for path in files if path.suffix.lower() != ".doc"]
    return [(path.name, path.read_bytes()) for path in files]


def _sentences() -> list[str]:
    sentences: list[str] = []
    for path in sorted(CORPUS_DIR.glob("*.txt")) + sorted(SAMPLES_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        sentences += [s.strip() for s in re.split(r"(?<=[.!?؟])\s+", text) if len(s.strip()) > 40]
    return sentences


def _synthetic(index: int, sentences: list[str], sections: int = 24) -> bytes:
    rng = random.Random(index)
    body = [
        f"Section {k + 1}\n\n" + " ".join(rng.sample(sentences, min(6, len(sentences))))
        for k in range(sections)
    ]
    return (f"Synthetic report {index}\n\n" + "\n\n".join(body)).encode("utf-8")


def run(targets: tuple[int, ...], work: Path) -> dict:
    # Isolated stores: blank QDRANT_URL wins over .env (load_env_file never overrides).
    os.environ["QDRANT_URL"] = ""
    os.environ["QDRANT_PATH"] = str(work / "qdrant")

    rss_start = process_rss_mb()
    started = time.perf_counter()
    from .embeddings import MultilingualEmbedder
    from .pipeline import DocumentPipeline
    from .semantic import SemanticAnalyzer
    from .storage import SQLStore, VectorStore

    embedder = MultilingualEmbedder()
    embedder.query("warm-up")
    cold_start = {
        "model_load_s": round(time.perf_counter() - started, 2),
        "rss_before_model_mb": _round(rss_start),
        "rss_after_model_mb": _round(process_rss_mb()),
    }
    sql = SQLStore(work / "scale.db")
    vectors = VectorStore(embedder.dimension)
    pipeline = DocumentPipeline(
        embedder=embedder,
        sql=sql,
        vectors=vectors,
        semantic_analyzer=SemanticAnalyzer(model=""),
    )
    min_chars = pipeline.chunker.min_chars

    def vector_count() -> int:
        return vectors.client.count(vectors.collection_name, exact=True).count

    steps: list[dict] = []

    def ingest(label: str, items: list[tuple[str, bytes]]) -> None:
        pages = chunks = 0
        stage_ms: dict[str, float] = {}
        with RssPeak() as peak:
            began = time.perf_counter()
            for name, content in items:
                result = pipeline.ingest(name, content)
                chunks += result.chunks_created
                pages += result.page_count or 0
                for stage, status in result.stage_statuses.items():
                    if "ms" in status:
                        stage_ms[stage] = stage_ms.get(stage, 0.0) + status["ms"]
            wall = time.perf_counter() - began
        row = {
            "step": label,
            "documents_added": len(items),
            "pages_added": pages,
            "chunks_added": chunks,
            "wall_s": round(wall, 2),
            "documents_per_s": round(len(items) / wall, 2) if wall else None,
            "chunks_per_s": round(chunks / wall, 1) if wall else None,
            "stage_ms_totals": {stage: round(ms) for stage, ms in stage_ms.items()},
            "peak_rss_mb": _round(peak.peak_mb),
            "rss_after_mb": _round(process_rss_mb()),
            "total_documents": sql.document_count(),
            "total_vectors": vector_count(),
            "sqlite_mb": round((work / "scale.db").stat().st_size / (1024 * 1024), 2),
            "qdrant_mb": _dir_mb(work / "qdrant"),
            "latency_dense": _latency(pipeline, "dense", False),
            "latency_sparse": _latency(pipeline, "sparse", False),
            "latency_hybrid_rerank": _latency(pipeline, "hybrid", True),
            "chunk_coherence": chunk_coherence(sql.all_chunk_texts(), min_chars),
        }
        steps.append(row)
        print(
            f"[scale] {label}: {row['total_vectors']} vectors, "
            f"{row['chunks_per_s']} chunks/s, peak RSS {row['peak_rss_mb']} MB, "
            f"hybrid p95 {row['latency_hybrid_rerank']['p95_ms']} ms",
            flush=True,
        )

    real = _real_documents()
    if not real:
        raise SystemExit("No sample or corpus documents found; run from the repository root.")
    ingest("1 document", real[:1])
    ingest(f"all bundled samples + corpus ({len(real) - 1} more)", real[1:])

    sentences = _sentences()
    counter = 0
    for target in sorted(targets):
        batch: list[tuple[str, bytes]] = []
        # ~25 chunks per synthetic report at the default chunk size.
        while vector_count() + 25 * len(batch) < target:
            counter += 1
            batch.append((f"synthetic_{counter}.txt", _synthetic(counter, sentences)))
        if batch:
            ingest(f"grow to ~{target} vectors (+{len(batch)} synthetic)", batch)

    final_vectors = vector_count()
    vectors.client.close()
    began = time.perf_counter()
    reopened = VectorStore(embedder.dimension)
    reopen_s = round(time.perf_counter() - began, 2)
    reopened.client.close()
    return {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_logical": os.cpu_count(),
            "embedding_model": getattr(embedder, "model_name", None),
            "inference": "CPU (sentence-transformers)",
            "antiword_available": bool(shutil.which("antiword")),
        },
        "cold_start": cold_start,
        "steps": steps,
        "reopen_at_final_size": {"vectors": final_vectors, "seconds": reopen_s},
        "notes": (
            "RSS includes the embedding model. Synthetic reports are sentence samples of the "
            "bundled corpus: they measure scale behaviour, not answer quality."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", default="benchmarks/scale_results.json")
    parser.add_argument(
        "--targets",
        default="500,1000",
        help="Comma-separated vector counts to grow the store to (default: 500,1000)",
    )
    args = parser.parse_args()
    targets = tuple(int(value) for value in args.targets.split(",") if value.strip())
    work = Path(tempfile.mkdtemp(prefix="pyxon_scale_"))
    try:
        report = run(targets, work)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[scale] report written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
