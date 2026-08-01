"""
sql_store.py
SQLite-backed relational store for document and chunk metadata --
the structured counterpart to the vector store. Useful for queries the
vector index can't answer well, e.g. "how many chunks came from
document X" or "list every chunk generated with the dynamic strategy".
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone


SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_path TEXT NOT NULL,
    file_type TEXT NOT NULL,
    strategy TEXT NOT NULL,
    num_paragraphs INTEGER NOT NULL,
    num_chunks INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    topic TEXT,
    key_concepts TEXT,
    summary TEXT
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    document_id INTEGER NOT NULL,
    chunk_order INTEGER NOT NULL,
    strategy TEXT NOT NULL,
    section_title TEXT,
    char_length INTEGER NOT NULL,
    FOREIGN KEY (document_id) REFERENCES documents(id)
);
"""


class SqlStore:
    def __init__(self, db_path: str = "./metadata.db"):
        self._db_path = db_path
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def add_document(self, source_path: str, file_type: str, strategy: str,
                      num_paragraphs: int, num_chunks: int,
                      topic: str | None = None,
                      key_concepts: list[str] | None = None,
                      summary: str | None = None) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO documents (source_path, file_type, strategy, "
                "num_paragraphs, num_chunks, created_at, topic, key_concepts, summary) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (source_path, file_type, strategy, num_paragraphs, num_chunks,
                 datetime.now(timezone.utc).isoformat(), topic,
                 json.dumps(key_concepts) if key_concepts else None, summary),
            )
            return cur.lastrowid

    def add_chunks(self, document_id: int, chunks: list) -> None:
        with self._connect() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO chunks (chunk_id, document_id, chunk_order, "
                "strategy, section_title, char_length) VALUES (?, ?, ?, ?, ?, ?)",
                [(c.chunk_id, document_id, c.order, c.strategy,
                  c.section_title, len(c.text)) for c in chunks],
            )

    def get_documents(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM documents ORDER BY id DESC").fetchall()
            docs = [dict(r) for r in rows]
            for d in docs:
                if d.get("key_concepts"):
                    try:
                        d["key_concepts"] = json.loads(d["key_concepts"])
                    except (json.JSONDecodeError, TypeError):
                        d["key_concepts"] = []
                else:
                    d["key_concepts"] = []
            return docs

    def get_chunks_for_document(self, document_id: int) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM chunks WHERE document_id = ? ORDER BY chunk_order",
                (document_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def stats(self) -> dict:
        with self._connect() as conn:
            n_docs = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            n_chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            by_strategy = conn.execute(
                "SELECT strategy, COUNT(*) as n FROM chunks GROUP BY strategy"
            ).fetchall()
            return {
                "num_documents": n_docs,
                "num_chunks": n_chunks,
                "chunks_by_strategy": {r["strategy"]: r["n"] for r in by_strategy},
            }
