# ruff: noqa: E501, B007 - one-off audit harness (see benchmarks/audit_2026-12-01/README.md)
"""Isolated format / ingestion audit. Uses a temporary SQLite + embedded Qdrant; never the live store.

Usage: python audit_formats.py <docs_dir> <pdf_dir> <out_json>
"""

import gc
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

import psutil

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
WORK = Path(tempfile.mkdtemp(prefix="pyxon_audit_"))
os.environ["QDRANT_URL"] = ""
os.environ["QDRANT_PATH"] = str(WORK / "qdrant")
os.environ["SQLITE_PATH"] = str(WORK / "audit.db")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from rapidfuzz import fuzz  # noqa: E402

from pyxon_parser.arabic import normalize_for_search  # noqa: E402
from pyxon_parser.embeddings import MultilingualEmbedder  # noqa: E402
from pyxon_parser.health import database_health  # noqa: E402
from pyxon_parser.pipeline import DocumentPipeline  # noqa: E402
from pyxon_parser.semantic import SemanticAnalyzer  # noqa: E402
from pyxon_parser.storage import SQLStore, VectorStore  # noqa: E402

HARAKAT = re.compile(r"[ً-ْ]")
docs_dir, pdf_dir, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
proc = psutil.Process()


class Peak:
    def __init__(self):
        self.peak = proc.memory_info().rss
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, proc.memory_info().rss)
            time.sleep(0.02)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


def squash(text: str) -> str:
    return re.sub(r"[\s|]+", "", text)


rss0 = proc.memory_info().rss
t0 = time.perf_counter()
embedder = MultilingualEmbedder()
embedder.documents(["warm-up"])  # force model load
model_load_s = time.perf_counter() - t0
rss_model = proc.memory_info().rss
sql = SQLStore(os.environ["SQLITE_PATH"])
vectors = VectorStore(embedder.dimension)
pipeline = DocumentPipeline(
    embedder=embedder, sql=sql, vectors=vectors, semantic_analyzer=SemanticAnalyzer(model="")
)

cases = []
for path in sorted(docs_dir.iterdir()):
    cases.append((path.name, path, docs_dir / f"{path.stem}.txt"))
for path in sorted(pdf_dir.iterdir()):
    cases.append((path.name, path, None))

rows = []
for name, path, reference in cases:
    content = path.read_bytes()
    row = {"file": name, "format": path.suffix.lower(), "bytes": len(content)}
    gc.collect()
    rss_before = proc.memory_info().rss
    started = time.perf_counter()
    try:
        with Peak() as peak:
            result = pipeline.ingest(name, content)
        row["status"] = "ok"
        row["total_ms"] = round((time.perf_counter() - started) * 1000, 1)
        row["peak_rss_delta_mb"] = round((peak.peak - rss_before) / 2**20, 1)
        row["stages_ms"] = {k: v.get("ms") for k, v in result.stage_statuses.items() if "ms" in v}
        row["final_validation"] = result.stage_statuses.get("final_validation")
        row.update(
            language=result.language,
            strategy=result.strategy.value,
            reasons=list(result.strategy_reasons),
            pages=result.page_count,
            chunks=result.chunks_created,
            words=result.word_count,
            ocr_pages=list(result.ocr_processed_pages),
            unresolved=list(result.processing_diagnostics.get("unresolved_pages", ())),
            coverage_missing_pages=list(
                result.processing_diagnostics.get("chunk_coverage_missing_pages", ())
            ),
            warnings=list(result.extraction_warnings)[:3],
            provenance_ok=(result.processing_diagnostics.get("provenance_validation") or {}).get(
                "valid"
            ),
        )
        with sql.connect() as db:
            row["sql_chunk_rows"] = db.execute(
                "SELECT COUNT(*) FROM chunks WHERE document_id=?", (result.document_id,)
            ).fetchone()[0]
            media = db.execute(
                "SELECT media_type, document_metadata FROM documents WHERE id=?",
                (result.document_id,),
            ).fetchone()
            row["media_type"] = media[0]
            meta = json.loads(media[1] or "{}")
            row["extraction_mode"] = meta.get("extraction_mode")
            row["engines"] = sorted(
                {
                    e
                    for r in db.execute(
                        "SELECT metadata FROM chunks WHERE document_id=?", (result.document_id,)
                    )
                    for e in json.loads(r[0]).get("extraction_engines", [])
                }
            )
            text = "\n".join(
                r[0]
                for r in db.execute(
                    "SELECT text FROM chunks WHERE document_id=? ORDER BY position",
                    (result.document_id,),
                )
            )
        row["qdrant_points"] = len(vectors.point_ids(result.document_id))
        if reference and reference.exists():
            ref = reference.read_text(encoding="utf-8")
            row["fidelity_ratio"] = round(fuzz.ratio(squash(ref), squash(text)) / 100, 3)
            row["fidelity_ratio_no_diacritics"] = round(
                fuzz.ratio(squash(normalize_for_search(ref)), squash(normalize_for_search(text)))
                / 100,
                3,
            )
            ref_h, got_h = len(HARAKAT.findall(ref)), len(HARAKAT.findall(text))
            if ref_h:
                row["harakat_source"], row["harakat_extracted"] = ref_h, got_h
            row["table_cells_found"] = (
                all(cell.strip() in text for cell in re.findall(r"[^|\n]+", ref) if "|" in ref)
                if "|" in ref
                else None
            )
    except Exception as error:  # noqa: BLE001 - recorded
        row["status"] = "error"
        row["total_ms"] = round((time.perf_counter() - started) * 1000, 1)
        row["error"] = f"{type(error).__name__}: {str(error)[:220]}"
        stage = getattr(error, "stage", None)
        if stage:
            row["failed_stage"] = stage
            cause = error.__cause__
            row["cause"] = f"{type(cause).__name__}: {str(cause)[:200]}" if cause else None
    rows.append(row)
    print(json.dumps(row, ensure_ascii=False)[:400], flush=True)

health = database_health(sql, vectors, embedder)
summary = {
    "environment": {
        "python": sys.version.split()[0],
        "cpu": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "embedding_model": embedder.model_name,
        "model_load_s": round(model_load_s, 2),
        "rss_start_mb": round(rss0 / 2**20, 1),
        "rss_after_model_mb": round(rss_model / 2**20, 1),
        "rss_end_mb": round(proc.memory_info().rss / 2**20, 1),
        "antiword_on_path": bool(shutil.which("antiword")),
    },
    "rows": rows,
    "health": {
        k: health.get(k)
        for k in (
            "backend",
            "vector_count",
            "sql_chunks",
            "sql_documents",
            "missing_vectors",
            "orphaned_vectors",
            "stale_vectors",
            "duplicate_payload_chunk_ids",
            "payload_mismatches",
            "sync_status",
        )
    },
    "work_dir": str(WORK),
}
out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
vectors.client.close()
print("health:", summary["health"])
print("env:", summary["environment"])
