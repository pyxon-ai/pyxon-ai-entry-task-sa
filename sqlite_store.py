import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


class SQLiteStore:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._initialize()

    def _initialize(self):
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT,
                    filename TEXT,
                    created_at TEXT,
                    chunk_text TEXT,
                    summary TEXT,
                    metadata TEXT
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_filename ON chunks(filename)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id)")

    def insert_chunks(self, chunk_records: List[Dict[str, Any]]):
        with sqlite3.connect(self.db_path) as conn:
            for chunk in chunk_records:
                conn.execute(
                    "INSERT OR REPLACE INTO chunks (chunk_id, document_id, filename, created_at, chunk_text, summary, metadata) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        chunk["chunk_id"],
                        chunk.get("document_id"),
                        chunk.get("filename"),
                        chunk.get("created_at") or datetime.utcnow().isoformat(),
                        chunk.get("chunk_text"),
                        chunk.get("summary"),
                        json.dumps(chunk.get("metadata", {}), ensure_ascii=False),
                    ),
                )

    def filter_chunk_ids(self, filters: Optional[Dict[str, Any]] = None) -> List[str]:
        if not filters:
            return []

        where_clauses = []
        params: List[Any] = []
        for key, value in filters.items():
            if value is None:
                continue
            if isinstance(value, list):
                placeholders = ",".join("?" for _ in value)
                where_clauses.append(f"{key} IN ({placeholders})")
                params.extend(value)
            else:
                where_clauses.append(f"{key} = ?")
                params.append(value)

        if not where_clauses:
            return []

        query = f"SELECT chunk_id FROM chunks WHERE {' AND '.join(where_clauses)}"
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(query, params)
            return [row[0] for row in cursor.fetchall()]

    def fetch_chunks(self, chunk_ids: List[str]) -> List[Dict[str, Any]]:
        if not chunk_ids:
            return []

        placeholders = ",".join("?" for _ in chunk_ids)
        query = f"SELECT chunk_id, document_id, filename, created_at, chunk_text, summary, metadata FROM chunks WHERE chunk_id IN ({placeholders})"
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(query, chunk_ids)
            results = []
            for row in cursor.fetchall():
                results.append(
                    {
                        "chunk_id": row[0],
                        "document_id": row[1],
                        "filename": row[2],
                        "created_at": row[3],
                        "chunk_text": row[4],
                        "summary": row[5],
                        "metadata": json.loads(row[6]) if row[6] else {},
                    }
                )
            return results

    def search_metadata(self, query: str, top_k: int = 20) -> List[Dict[str, Any]]:
        query_text = f"%{query}%"
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT chunk_id, document_id, filename, created_at, chunk_text, summary, metadata FROM chunks WHERE filename LIKE ? OR summary LIKE ? OR chunk_text LIKE ? LIMIT ?",
                (query_text, query_text, query_text, top_k),
            )
            return [
                {
                    "chunk_id": row[0],
                    "document_id": row[1],
                    "filename": row[2],
                    "created_at": row[3],
                    "chunk_text": row[4],
                    "summary": row[5],
                    "metadata": json.loads(row[6]) if row[6] else {},
                }
                for row in cursor.fetchall()
            ]
