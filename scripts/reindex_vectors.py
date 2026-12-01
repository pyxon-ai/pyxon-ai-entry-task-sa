"""Re-index every SQL chunk into the Qdrant backend configured in .env / the environment.

Reads chunks from SQLite (read-only), embeds their text with the same model the ingestion
pipeline uses, and upserts them with the same point IDs and payload. Upsert only: nothing is
deleted from SQLite or Qdrant. Re-running is safe (same IDs overwrite the same points).

Usage:  PYTHONPATH=src python scripts/reindex_vectors.py [--batch 64] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pyxon_parser.embeddings import MultilingualEmbedder  # noqa: E402
from pyxon_parser.env import load_env_file  # noqa: E402
from pyxon_parser.health import database_health  # noqa: E402
from pyxon_parser.models import Chunk  # noqa: E402
from pyxon_parser.storage import SQLStore, VectorStore  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--dry-run", action="store_true", help="count only, write nothing")
    parser.add_argument("--env-file", default=".env")
    args = parser.parse_args()

    load_env_file(args.env_file)
    sqlite_path = os.getenv("SQLITE_PATH", "data/pyxon.db")
    source = sqlite3.connect(f"file:{Path(sqlite_path).as_posix()}?mode=ro", uri=True)
    source.row_factory = sqlite3.Row
    rows = source.execute(
        "SELECT id, document_id, position, text, normalized_text, page_start, page_end, "
        "section, metadata FROM chunks ORDER BY document_id, position"
    ).fetchall()
    source.close()
    chunks = [
        Chunk(
            id=str(row["id"]),
            document_id=str(row["document_id"]),
            position=int(row["position"]),
            text=row["text"],
            normalized_text=row["normalized_text"],
            page_start=row["page_start"],
            page_end=row["page_end"],
            section=row["section"],
            metadata=json.loads(row["metadata"] or "{}"),
        )
        for row in rows
    ]

    embedder = MultilingualEmbedder()
    vectors = VectorStore(embedder.dimension)
    # Location only (scheme://host or a path); the API key is never printed.
    print(f"target: {vectors.backend} {vectors.location} | chunks in SQL: {len(chunks)}")
    if args.dry_run:
        return 0

    started = time.perf_counter()
    for start in range(0, len(chunks), args.batch):
        batch = chunks[start : start + args.batch]
        vectors.upsert(batch, embedder.documents([chunk.text for chunk in batch]))
        print(f"  upserted {start + len(batch)}/{len(chunks)}")
    print(f"done in {time.perf_counter() - started:.1f}s")

    report = database_health(SQLStore(sqlite_path), vectors, embedder)
    search = report.get("search_test") or {}
    summary = {
        key: report.get(key)
        for key in (
            "backend",
            "connected",
            "collections",
            "vector_count",
            "sql_chunks",
            "sql_documents",
            "vector_size",
            "distance",
            "missing_vectors",
            "orphaned_vectors",
            "stale_vectors",
            "payload_mismatches",
            "duplicate_payload_chunk_ids",
            "sync_status",
        )
    }
    summary["search_test"] = {
        key: search.get(key)
        for key in ("passed", "self_retrieved_rank", "all_hits_in_sql", "qdrant_search_ms")
    }
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0 if report.get("sync_status") == "synchronized" else 1


if __name__ == "__main__":
    raise SystemExit(main())
