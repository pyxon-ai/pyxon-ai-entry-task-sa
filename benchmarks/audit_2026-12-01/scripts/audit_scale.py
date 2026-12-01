# ruff: noqa: E501, B007 - one-off audit harness (see benchmarks/audit_2026-12-01/README.md)
"""Controlled performance / memory / scalability measurement in an isolated store.

Workloads grow step by step; after each step ingestion throughput, RSS and retrieval latency
(dense / sparse / hybrid+rerank, 20 queries) are measured. Synthetic documents are built from
the repository's own benchmark corpus with per-document shuffling so hashes and chunks differ.
Usage: python audit_scale.py <audit_dir> <out_json>
"""

import json
import os
import random
import re
import statistics as st
import sys
import tempfile
import threading
import time
from pathlib import Path

import psutil

sys.path.insert(0, "src")
WORK = Path(tempfile.mkdtemp(prefix="pyxon_scale_"))
os.environ["QDRANT_URL"] = ""
os.environ["QDRANT_PATH"] = str(WORK / "qdrant")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
proc = psutil.Process()
rss = lambda: round(proc.memory_info().rss / 2**20, 1)  # noqa: E731

A = Path(sys.argv[1])
out = Path(sys.argv[2])

t = time.perf_counter()
rss_import0 = rss()
from pyxon_parser.embeddings import MultilingualEmbedder  # noqa: E402
from pyxon_parser.pipeline import DocumentPipeline  # noqa: E402
from pyxon_parser.semantic import SemanticAnalyzer  # noqa: E402
from pyxon_parser.storage import SQLStore, VectorStore  # noqa: E402

embedder = MultilingualEmbedder()
embedder.query("warm")
cold = {
    "model_load_s": round(time.perf_counter() - t, 2),
    "rss_before_mb": rss_import0,
    "rss_after_model_mb": rss(),
}
sql = SQLStore(WORK / "scale.db")
vectors = VectorStore(embedder.dimension)
pipeline = DocumentPipeline(
    embedder=embedder, sql=sql, vectors=vectors, semantic_analyzer=SemanticAnalyzer(model="")
)


class Peak:
    def __enter__(self):
        self.peak, self.stop = proc.memory_info().rss, threading.Event()
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()
        return self

    def run(self):
        while not self.stop.is_set():
            self.peak = max(self.peak, proc.memory_info().rss)
            time.sleep(0.02)

    def __exit__(self, *a):
        self.stop.set()
        self.t.join()


sentences = []
for p in sorted(Path("benchmarks/corpus").glob("*.txt")) + sorted((A / "docs").glob("*.txt")):
    sentences += [
        s.strip()
        for s in re.split(r"(?<=[.!?؟])\s+", p.read_text(encoding="utf-8"))
        if len(s.strip()) > 40
    ]


def synthetic(i: int, paragraphs: int = 24) -> bytes:
    rng = random.Random(i)
    body = [f"Section {k + 1}\n\n" + " ".join(rng.sample(sentences, 6)) for k in range(paragraphs)]
    return (f"Synthetic report {i}\n\n" + "\n\n".join(body)).encode("utf-8")


QUERIES = [
    "What is the default retention?",
    "How long can a laptop be borrowed?",
    "ما هي طاقة المحطة اليومية؟",
    "كم مرة تغسل الأغشية؟",
    "Why did the consumer stall?",
    "ما الذي اشتراه سليم؟",
    "rate limit per key",
    "التناضح العكسي",
    "leaf litter soil moisture",
    "Weekly warehouse parcels",
    "badge status approved",
    "ما هو الحد الأقصى للطلبات؟",
    "palm irrigation",
    "courier delivery",
    "decimal numbers lesson",
    "payments refund policy",
    "Northbridge observatory telescope",
    "مرصد المياه",
    "dispatch time",
    "النخيل",
]


def latency(strategy, rerank):
    times = []
    for q in QUERIES:
        s = time.perf_counter()
        pipeline.search(q, limit=5, strategy=strategy, rerank=rerank)
        times.append((time.perf_counter() - s) * 1000)
    times.sort()
    return {
        "p50": round(st.median(times), 1),
        "p95": round(times[int(0.95 * (len(times) - 1))], 1),
        "mean": round(st.mean(times), 1),
    }


def dir_mb(path: Path):
    return round(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 2**20, 2)


steps = []
counter = [0]


def ingest(label, items):
    stage_totals = {}
    pages = chunks = 0
    with Peak() as peak:
        s = time.perf_counter()
        for name, content in items:
            r = pipeline.ingest(name, content)
            chunks += r.chunks_created
            pages += r.page_count
            for k, v in r.stage_statuses.items():
                if "ms" in v:
                    stage_totals[k] = stage_totals.get(k, 0) + v["ms"]
        wall = time.perf_counter() - s
    total_chunks = vectors.client.count(vectors.collection_name, exact=True).count
    row = {
        "step": label,
        "docs_added": len(items),
        "pages_added": pages,
        "chunks_added": chunks,
        "wall_s": round(wall, 2),
        "chunks_per_s": round(chunks / wall, 1) if wall else None,
        "stage_ms_totals": {k: round(v) for k, v in stage_totals.items()},
        "peak_rss_mb": round(peak.peak / 2**20, 1),
        "rss_after_mb": rss(),
        "total_vectors": total_chunks,
        "sqlite_mb": round((WORK / "scale.db").stat().st_size / 2**20, 2),
        "qdrant_mb": dir_mb(WORK / "qdrant"),
        "latency_dense": latency("dense", False),
        "latency_sparse": latency("sparse", False),
        "latency_hybrid_rerank": latency("hybrid", True),
    }
    steps.append(row)
    print(json.dumps(row)[:700], flush=True)


ingest("1 small TXT", [("report_uniform.txt", (A / "docs/report_uniform.txt").read_bytes())])
ingest(
    "small collection: 13 DOCX/TXT",
    [
        (p.name, p.read_bytes())
        for p in sorted((A / "docs").glob("*"))
        if p.suffix in (".docx", ".txt") and p.name != "report_uniform.txt"
    ],
)
ingest(
    "4 long Arabic PDFs (206 pages)",
    [(p.name, p.read_bytes()) for p in sorted((A / "pdfs").glob("reg_*.pdf"))],
)
for target in (1000, 2000, 4000):
    batch = []
    while True:
        current = vectors.client.count(vectors.collection_name, exact=True).count
        need = target - current - sum(1 for _ in batch) * 25
        if need <= 0:
            break
        counter[0] += 1
        batch.append((f"synthetic_{counter[0]}.txt", synthetic(counter[0])))
    ingest(f"grow to ~{target} vectors (+{len(batch)} synthetic docs)", batch)

# Cold reopen of the store at the final size.
vectors.client.close()
s = time.perf_counter()
reopened = VectorStore(embedder.dimension)
reopen_s = round(time.perf_counter() - s, 2)
final = reopened.client.count(reopened.collection_name, exact=True).count
reopened.client.close()
report = {
    "hardware": {
        "cpu_logical": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "gpu": "not used (CPU inference)",
    },
    "cold_start": cold,
    "steps": steps,
    "reopen_at_final_size": {"vectors": final, "seconds": reopen_s},
}
out.write_text(json.dumps(report, indent=1), encoding="utf-8")
print("reopen:", report["reopen_at_final_size"], "cold:", cold)
