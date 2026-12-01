# ruff: noqa: E402, E501 - measurement harness (see docs/PERFORMANCE_OPTIMIZATION_REPORT.md)
"""Profile one real ingestion end to end in an isolated store.

Usage: python profile_ingest.py <pdf> <out_json> [label] [--repeat-open]
Records every pipeline stage, the embedding / Qdrant split and every model request
(operation, start offset, latency, tokens, retries, outcome). No keys or document text
are written.
"""

import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

repo = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(repo / "src"))
os.chdir(repo)
from pyxon_parser.env import load_env_file  # noqa: E402

load_env_file(repo / ".env")
work = Path(tempfile.mkdtemp(prefix="pyxon_profile_"))
os.environ["QDRANT_URL"] = ""
os.environ["QDRANT_PATH"] = str(work / "qdrant")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import psutil  # noqa: E402

from pyxon_parser import llm_client  # noqa: E402
from pyxon_parser.embeddings import MultilingualEmbedder  # noqa: E402
from pyxon_parser.pipeline import DocumentPipeline  # noqa: E402
from pyxon_parser.semantic import SemanticAnalyzer  # noqa: E402
from pyxon_parser.storage import SQLStore, VectorStore  # noqa: E402

pdf = Path(sys.argv[1])
out = Path(sys.argv[2])
label = sys.argv[3] if len(sys.argv) > 3 else "run"
T0 = [time.perf_counter()]
requests: list[dict] = []
lock = threading.Lock()

original_chat = llm_client.LLMClient.chat


def traced_chat(self, messages, *, operation, **kwargs):
    started = time.perf_counter()
    info, error = {}, None
    try:
        content, info = original_chat(self, messages, operation=operation, **kwargs)
        return content, info
    except Exception as exc:  # noqa: BLE001
        error = getattr(exc, "kind", type(exc).__name__)
        raise
    finally:
        ended = time.perf_counter()
        usage = (info or {}).get("usage") or {}
        with lock:
            requests.append(
                {
                    "operation": operation,
                    "start_s": round(started - T0[0], 2),
                    "end_s": round(ended - T0[0], 2),
                    "latency_s": round(ended - started, 2),
                    "ok": error is None,
                    "error": error,
                    "prompt_tokens": usage.get("prompt_tokens") or 0,
                    "completion_tokens": usage.get("completion_tokens") or 0,
                    "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get(
                        "reasoning_tokens"
                    )
                    or 0,
                    "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                    or 0,
                    "input_chars": sum(len(m.get("content", "")) for m in messages),
                }
            )


llm_client.LLMClient.chat = traced_chat

rss = psutil.Process()
t = time.perf_counter()
embedder = MultilingualEmbedder()
embedder.query("warm-up")
model_load_s = time.perf_counter() - t

timings = {"embed_s": 0.0, "upsert_s": 0.0}
original_documents = embedder.documents


def timed_documents(texts):
    s = time.perf_counter()
    try:
        return original_documents(texts)
    finally:
        timings["embed_s"] += time.perf_counter() - s


embedder.documents = timed_documents
sql = SQLStore(work / "profile.db")
vectors = VectorStore(embedder.dimension)
original_upsert = vectors.upsert


def timed_upsert(chunks, vecs):
    s = time.perf_counter()
    try:
        return original_upsert(chunks, vecs)
    finally:
        timings["upsert_s"] += time.perf_counter() - s


vectors.upsert = timed_upsert
analyzer = SemanticAnalyzer()
pipeline = DocumentPipeline(embedder=embedder, sql=sql, vectors=vectors, semantic_analyzer=analyzer)

content = pdf.read_bytes()
T0[0] = time.perf_counter()
result = pipeline.ingest(pdf.name, content)
total_s = time.perf_counter() - T0[0]

open_runs = []
if "--repeat-open" in sys.argv:
    for _ in range(2):
        before = len(requests)
        s = time.perf_counter()
        pipeline.ingest(pdf.name, content)
        open_runs.append(
            {"seconds": round(time.perf_counter() - s, 2), "requests": len(requests) - before}
        )

summary = result.semantic_summary
diagnostics = (summary.diagnostics if summary else {}) or {}
report = {
    "label": label,
    "document": pdf.name,
    "model": analyzer.model,
    "model_load_s": round(model_load_s, 2),
    "total_ingest_s": round(total_s, 2),
    "stages": result.stage_statuses,
    "embedding_s": round(timings["embed_s"], 2),
    "qdrant_upsert_s": round(timings["upsert_s"], 2),
    "pages": result.page_count,
    "chunks": result.chunks_created,
    "semantic_status": summary.status if summary else None,
    "coverage": diagnostics.get("coverage"),
    "concepts": len(summary.concepts) if summary else 0,
    "entities": len(summary.entities) if summary else 0,
    "topics": len(summary.topics) if summary else 0,
    "suggested_questions": len(summary.suggested_questions) if summary else 0,
    "central_idea_support": diagnostics.get("central_idea_support"),
    "requests": sorted(requests, key=lambda r: r["start_s"]),
    "request_totals": {
        "count": len(requests),
        "errors": sum(1 for r in requests if not r["ok"]),
        "reasoning_tokens": sum(r["reasoning_tokens"] for r in requests),
        "prompt_tokens": sum(r["prompt_tokens"] for r in requests),
        "completion_tokens": sum(r["completion_tokens"] for r in requests),
        "cached_tokens": sum(r["cached_tokens"] for r in requests),
    },
    "reopen_runs": open_runs,
    "peak_rss_mb": round(rss.memory_info().rss / 2**20, 1),
}
out.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
print(
    json.dumps(
        {
            k: report[k]
            for k in (
                "total_ingest_s",
                "embedding_s",
                "qdrant_upsert_s",
                "chunks",
                "semantic_status",
                "request_totals",
                "reopen_runs",
            )
        },
        ensure_ascii=False,
    )
)
for r in report["requests"]:
    print(
        r["operation"],
        r["start_s"],
        r["end_s"],
        r["latency_s"],
        r["error"],
        r["prompt_tokens"],
        r["completion_tokens"],
        r["input_chars"],
    )
