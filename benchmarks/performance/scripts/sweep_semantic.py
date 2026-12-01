# ruff: noqa: E402, E501 - measurement harness (see docs/PERFORMANCE_OPTIMIZATION_REPORT.md)
"""Measure document-wide semantic analysis on fixed chunks under different settings.

Usage: python sweep_semantic.py <pdf> <out_json> <config> [<config> ...]
config = "p=<workers>[,effort=<low|medium|none>]"
The PDF is parsed and chunked once (no embeddings, no LLM); each configuration then runs
HierarchicalDocumentAnalyzer on the same chunks. Records per-request latency, tokens
(incl. reasoning tokens when reported) and the analysis outcome. No key or text logged.
"""

import json
import os
import sys
import threading
import time
from pathlib import Path

repo = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(repo / "src"))
os.chdir(repo)
from pyxon_parser.env import load_env_file  # noqa: E402

load_env_file(repo / ".env")

from pyxon_parser import llm_client  # noqa: E402
from pyxon_parser.analysis import ContentAnalyzer  # noqa: E402
from pyxon_parser.chunking import IntelligentChunker  # noqa: E402
from pyxon_parser.document_analysis import HierarchicalDocumentAnalyzer  # noqa: E402
from pyxon_parser.parsers import DocumentParser  # noqa: E402
from pyxon_parser.semantic import SemanticAnalyzer  # noqa: E402

pdf, out = Path(sys.argv[1]), Path(sys.argv[2])
configs = sys.argv[3:]
document = DocumentParser().parse(pdf.name, pdf.read_bytes())
analysis = ContentAnalyzer().analyze(document)
chunks = IntelligentChunker.from_environment().chunk("doc", document, analysis)

records: list[dict] = []
lock = threading.Lock()
T0 = [0.0]
original_chat = llm_client.LLMClient.chat
EFFORT = [None]


def traced_chat(self, messages, *, operation, **kwargs):
    started = time.perf_counter()
    error = None
    info = {}
    try:
        content, info = original_chat(self, messages, operation=operation, **kwargs)
        return content, info
    except Exception as exc:  # noqa: BLE001
        error = getattr(exc, "kind", type(exc).__name__)
        raise
    finally:
        usage = (info or {}).get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        with lock:
            records.append(
                {
                    "operation": operation,
                    "start_s": round(started - T0[0], 2),
                    "latency_s": round(time.perf_counter() - started, 2),
                    "error": error,
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "reasoning_tokens": details.get("reasoning_tokens"),
                    "cached_tokens": (usage.get("prompt_tokens_details") or {}).get(
                        "cached_tokens"
                    ),
                    "input_chars": sum(len(m.get("content", "")) for m in messages),
                }
            )


llm_client.LLMClient.chat = traced_chat

original_post = llm_client.LLMClient._post


def post_with_effort(self, payload, *, timeout):
    if EFFORT[0]:
        payload = {**payload, "reasoning_effort": EFFORT[0]}
    return original_post(self, payload, timeout=timeout)


llm_client.LLMClient._post = post_with_effort

runs = []
for config in configs:
    options = dict(item.split("=") for item in config.split(","))
    workers = int(options.get("p", "3"))
    EFFORT[0] = options.get("effort") if options.get("effort") not in (None, "none") else None
    semantic = SemanticAnalyzer()
    analyzer = HierarchicalDocumentAnalyzer(
        semantic.client, max_context_chars=semantic.max_context_chars, parallel_requests=workers
    )
    records.clear()
    T0[0] = time.perf_counter()
    try:
        summary = analyzer.analyze(document.name, chunks)
        outcome = {
            "status": summary.status,
            "concepts": len(summary.concepts),
            "entities": len(summary.entities),
            "topics": len(summary.topics),
            "questions": len(summary.suggested_questions),
            "central_idea_support": summary.diagnostics.get("central_idea_support"),
            "coverage": summary.diagnostics.get("coverage", {}).get("analysed_char_ratio"),
            "rejected_items": summary.diagnostics.get("rejected_items"),
        }
    except Exception as exc:  # noqa: BLE001
        outcome = {"status": "error", "error": getattr(exc, "kind", type(exc).__name__)}
    wall = time.perf_counter() - T0[0]
    run = {
        "config": config,
        "wall_s": round(wall, 2),
        "outcome": outcome,
        "requests": sorted(records, key=lambda r: r["start_s"]),
        "totals": {
            key: sum((r.get(key) or 0) for r in records)
            for key in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "cached_tokens")
        },
    }
    runs.append(run)
    print(
        config,
        run["wall_s"],
        json.dumps(outcome, ensure_ascii=False)[:300],
        run["totals"],
        flush=True,
    )

out.write_text(
    json.dumps(
        {"document": pdf.name, "chunks": len(chunks), "runs": runs}, indent=1, ensure_ascii=False
    ),
    encoding="utf-8",
)
