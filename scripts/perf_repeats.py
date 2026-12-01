"""Repeated cold/warm ingestion and query-latency measurements in isolated stores.

Usage:
    python scripts/perf_repeats.py <out.json> --repeats 5 \
        --workload small=benchmarks/corpus/heldout_en_policy.txt \
        --workload medium=<26-page.pdf> --workload large=<100-page.pdf> \
        --workload multi=benchmarks/corpus/*.txt

Every repeat runs in a fresh Python process, so "cold" includes importing the stack and
loading the embedding model; "warm" re-ingests the same files into a second fresh store in
that process (model loaded, nothing cached in the stores). The semantic LLM stage is
disabled (``run_semantic=False``); its cost is reported separately in
docs/PERFORMANCE_OPTIMIZATION_REPORT.md. SQLite and Qdrant live in temporary folders and
are deleted afterwards; the application's databases are never opened.

Per repeat: process RSS at start, after imports, after model load, peak during the cold
ingest (sampled every 50 ms), time to retrieval readiness (``ingest()`` wall clock) with
per-stage timings, and the latency of 20 hybrid+rerank queries on the warm store.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

QUERIES = (
    "ما الفكرة الرئيسية؟",
    "لماذا حدث ذلك؟",
    "من هو صاحب القرار؟",
    "كيف تم حل المشكلة؟",
    "متى بدأ المشروع؟",
    "What is the main recommendation?",
    "Why was the change made?",
    "Who is responsible for the review?",
    "ما النتائج التي توصل إليها الفريق؟",
    "What are the limits?",
)


def _rss_mb(process) -> float:
    return round(process.memory_info().rss / 2**20, 1)


def child(files: list[str], work: Path) -> dict:
    import psutil

    process = psutil.Process()
    record = {"rss_start_mb": _rss_mb(process)}
    started = time.perf_counter()
    os.environ["QDRANT_URL"] = ""
    os.environ["QDRANT_PATH"] = str(work / "cold" / "qdrant")
    from pyxon_parser.embeddings import MultilingualEmbedder
    from pyxon_parser.pipeline import DocumentPipeline, processing_timings
    from pyxon_parser.semantic import SemanticAnalyzer
    from pyxon_parser.storage import SQLStore, VectorStore

    record["import_s"] = round(time.perf_counter() - started, 3)
    record["rss_after_imports_mb"] = _rss_mb(process)
    started = time.perf_counter()
    embedder = MultilingualEmbedder()
    embedder.query("warm-up")
    record["model_load_s"] = round(time.perf_counter() - started, 3)
    record["rss_after_model_mb"] = _rss_mb(process)
    contents = [(Path(name).name, Path(name).read_bytes()) for name in files]

    def ingest_all(store: str) -> tuple[DocumentPipeline, dict]:
        os.environ["QDRANT_PATH"] = str(work / store / "qdrant")
        pipeline = DocumentPipeline(
            sql=SQLStore(work / store / "db.sqlite"),
            vectors=VectorStore(embedder.dimension),
            embedder=embedder,
            semantic_analyzer=SemanticAnalyzer(model=""),
        )
        peak = [_rss_mb(process)]
        done = threading.Event()

        def sample() -> None:
            while not done.wait(0.05):
                peak.append(_rss_mb(process))

        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        began = time.perf_counter()
        stages: dict[str, float] = {}
        chunks = 0
        for name, content in contents:
            result = pipeline.ingest(name, content, run_semantic=False)
            chunks += result.chunks_created
            for stage, ms in processing_timings(result.stage_statuses, result.elapsed_ms)[
                "stage_ms"
            ].items():
                stages[stage] = stages.get(stage, 0.0) + ms
        elapsed = time.perf_counter() - began
        done.set()
        sampler.join()
        return pipeline, {
            "ready_s": round(elapsed, 3),
            "chunks": chunks,
            "stage_ms": {key: round(value, 1) for key, value in stages.items()},
            "rss_peak_mb": max(peak),
        }

    _, record["cold"] = ingest_all("cold")
    pipeline, record["warm"] = ingest_all("warm")
    latencies = []
    for query in QUERIES * 2:
        began = time.perf_counter()
        pipeline.search(query, limit=5, strategy="hybrid", rerank=True)
        latencies.append((time.perf_counter() - began) * 1000)
    record["query_ms"] = [round(value, 2) for value in latencies]
    record["rss_end_mb"] = _rss_mb(process)
    return record


def _summary(values: list[float]) -> dict:
    ordered = sorted(values)

    def pct(q: float) -> float:
        return round(ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))], 3)

    return {
        "n": len(values),
        "median": round(statistics.median(values), 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
        "p50": pct(0.50),
        "p95": pct(0.95),
    }


def hardware() -> dict:
    import psutil

    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "memory_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "python": platform.python_version(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--workload", action="append", default=[])
    parser.add_argument("--child", nargs="*")
    parser.add_argument("--work", type=Path)
    args = parser.parse_args()
    if args.child is not None:
        args.output.write_text(json.dumps(child(args.child, args.work)), encoding="utf-8")
        return
    workloads = {}
    for spec in args.workload:
        name, pattern = spec.split("=", 1)
        workloads[name] = sorted(p for part in pattern.split(",") for p in glob.glob(part))
    report = {"hardware": hardware(), "repeats": args.repeats, "workloads": {}}
    for name, files in workloads.items():
        runs = []
        for repeat in range(args.repeats):
            work = Path(tempfile.mkdtemp(prefix="pyxon_perf_"))
            out = work / "result.json"
            try:
                subprocess.run(
                    [sys.executable, __file__, str(out), "--work", str(work), "--child", *files],
                    check=True,
                    env={**os.environ, "HF_HUB_OFFLINE": "1"},
                )
                runs.append(json.loads(out.read_text(encoding="utf-8")))
            finally:
                shutil.rmtree(work, ignore_errors=True)
            print(name, repeat + 1, runs[-1]["cold"]["ready_s"], runs[-1]["warm"]["ready_s"])
        queries = [value for run in runs for value in run["query_ms"]]
        report["workloads"][name] = {
            "files": [Path(f).name for f in files],
            "bytes": sum(Path(f).stat().st_size for f in files),
            "chunks": runs[0]["cold"]["chunks"],
            "import_s": _summary([r["import_s"] for r in runs]),
            "model_load_s": _summary([r["model_load_s"] for r in runs]),
            "cold_ready_s": _summary([r["cold"]["ready_s"] for r in runs]),
            "warm_ready_s": _summary([r["warm"]["ready_s"] for r in runs]),
            "warm_stage_ms_median": {
                stage: round(
                    statistics.median(r["warm"]["stage_ms"].get(stage, 0) for r in runs), 1
                )
                for stage in runs[0]["warm"]["stage_ms"]
            },
            "rss_after_imports_mb": _summary([r["rss_after_imports_mb"] for r in runs]),
            "rss_after_model_mb": _summary([r["rss_after_model_mb"] for r in runs]),
            "rss_peak_cold_mb": _summary([r["cold"]["rss_peak_mb"] for r in runs]),
            "rss_end_mb": _summary([r["rss_end_mb"] for r in runs]),
            "query_hybrid_rerank_ms": _summary(queries),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
