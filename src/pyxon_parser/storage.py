from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlparse

from qdrant_client import QdrantClient, models

from .arabic import clitic_variants, expand_clitics, normalize_for_search
from .models import Chunk, DocumentAnalysis, ParsedDocument

TEXT_REPRESENTATION_CONTRACT = {
    "raw_text": "raw_native_text (diagnostics only; never user-facing or indexed)",
    "source_text": "validated_display_text, falling back to display_text",
    "display_text": "source_text transformed only at render time",
    "retrieval_text": "retrieval_normalized_text, falling back to retrieval_text",
    "reading_text": "source_text; optional display modes are ephemeral",
}


class SQLStore:
    FTS_VERSION = 1  # bump to rebuild the derived chunks_fts index on open

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path or os.getenv("SQLITE_PATH", "data/pyxon.db"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def initialize(self) -> None:
        with self.connect() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    sha256 TEXT NOT NULL UNIQUE,
                    media_type TEXT NOT NULL,
                    language TEXT NOT NULL,
                    chunk_strategy TEXT NOT NULL,
                    strategy_reasons TEXT NOT NULL,
                    key_concepts TEXT NOT NULL,
                    semantic_summary TEXT NOT NULL DEFAULT '{}',
                    document_metadata TEXT NOT NULL DEFAULT '{}',
                    pipeline_version TEXT NOT NULL DEFAULT '',
                    source_content BLOB,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS document_pages (
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    page_number INTEGER NOT NULL,
                    raw_text TEXT NOT NULL,
                    display_text TEXT NOT NULL,
                    retrieval_text TEXT NOT NULL,
                    raw_native_text TEXT NOT NULL DEFAULT '',
                    raw_ocr_text TEXT NOT NULL DEFAULT '',
                    validated_display_text TEXT NOT NULL DEFAULT '',
                    retrieval_normalized_text TEXT NOT NULL DEFAULT '',
                    extraction_engine TEXT NOT NULL DEFAULT 'native',
                    metadata TEXT NOT NULL DEFAULT '{}',
                    PRIMARY KEY(document_id, page_number)
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    position INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    normalized_text TEXT NOT NULL,
                    page_start INTEGER,
                    page_end INTEGER,
                    section TEXT,
                    metadata TEXT NOT NULL,
                    UNIQUE(document_id, position)
                );
                CREATE TABLE IF NOT EXISTS semantic_analyses (
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    cache_key TEXT NOT NULL,
                    model TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY(document_id, cache_key)
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    normalized_text,
                    tokenize='unicode61 remove_diacritics 2'
                );
                """
            )
            columns = {row[1] for row in db.execute("PRAGMA table_info(documents)")}
            if "semantic_summary" not in columns:
                db.execute(
                    "ALTER TABLE documents ADD COLUMN semantic_summary TEXT NOT NULL DEFAULT '{}'"
                )
            if "document_metadata" not in columns:
                db.execute(
                    "ALTER TABLE documents ADD COLUMN document_metadata TEXT NOT NULL DEFAULT '{}'"
                )
            if "pipeline_version" not in columns:
                db.execute(
                    "ALTER TABLE documents ADD COLUMN pipeline_version TEXT NOT NULL DEFAULT ''"
                )
            if "source_content" not in columns:
                db.execute("ALTER TABLE documents ADD COLUMN source_content BLOB")
            page_columns = {row[1] for row in db.execute("PRAGMA table_info(document_pages)")}
            for name, definition in {
                "raw_native_text": "TEXT NOT NULL DEFAULT ''",
                "raw_ocr_text": "TEXT NOT NULL DEFAULT ''",
                "validated_display_text": "TEXT NOT NULL DEFAULT ''",
                "retrieval_normalized_text": "TEXT NOT NULL DEFAULT ''",
                "extraction_engine": "TEXT NOT NULL DEFAULT 'native'",
                "reconstructed_native_text": "TEXT NOT NULL DEFAULT ''",
            }.items():
                if name not in page_columns:
                    db.execute(f"ALTER TABLE document_pages ADD COLUMN {name} {definition}")
            # FTS index v1: tokens also indexed without attached clitics (و/ف/بال/لل).
            # The index is derived data, so it is rebuilt from the stored chunks.
            if db.execute("PRAGMA user_version").fetchone()[0] < self.FTS_VERSION:
                db.execute("DELETE FROM chunks_fts")
                db.executemany(
                    "INSERT INTO chunks_fts(chunk_id, normalized_text) VALUES (?, ?)",
                    [
                        (row[0], expand_clitics(row[1]))
                        for row in db.execute("SELECT id, normalized_text FROM chunks")
                    ],
                )
                db.execute(f"PRAGMA user_version = {self.FTS_VERSION}")

    def save(
        self,
        document_id: str,
        document: ParsedDocument,
        analysis: DocumentAnalysis,
        chunks: list[Chunk],
        source_content: bytes | None = None,
        pipeline_version: str = "",
    ) -> None:
        with self.connect() as db:
            previous = db.execute(
                "SELECT id, name, document_metadata FROM documents WHERE sha256 = ?",
                (document.sha256,),
            ).fetchone()
            # The same bytes uploaded under another name keep one record named after the
            # latest upload; earlier names are kept in the metadata, not lost.
            previous_names: list[str] = []
            if previous:
                earlier = json.loads(previous["document_metadata"] or "{}")
                previous_names = [
                    name
                    for name in [*earlier.get("previous_names", []), previous["name"]]
                    if name != document.name
                ]
            if previous:
                old_ids = db.execute(
                    "SELECT id FROM chunks WHERE document_id = ?", (previous["id"],)
                ).fetchall()
                db.executemany(
                    "DELETE FROM chunks_fts WHERE chunk_id = ?",
                    [(row["id"],) for row in old_ids],
                )
            # Cached document analyses survive a re-save of the same bytes: their cache key
            # includes the content hash and pipeline version, so a stale entry can never
            # match. Without this, ON DELETE CASCADE dropped them on every re-open.
            kept_analyses = (
                db.execute(
                    """SELECT cache_key, model, status, payload, created_at
                    FROM semantic_analyses WHERE document_id = ?""",
                    (previous["id"],),
                ).fetchall()
                if previous
                else []
            )
            if previous:
                db.execute("DELETE FROM documents WHERE id = ?", (previous["id"],))
            db.execute(
                """
                INSERT INTO documents
                (id, name, sha256, media_type, language, chunk_strategy,
                 strategy_reasons, key_concepts, semantic_summary,
                 document_metadata, pipeline_version, source_content)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    document.name,
                    document.sha256,
                    document.media_type,
                    analysis.language,
                    analysis.strategy.value,
                    json.dumps(analysis.reasons, ensure_ascii=False),
                    json.dumps(analysis.key_concepts, ensure_ascii=False),
                    json.dumps(
                        asdict(analysis.semantic_summary) if analysis.semantic_summary else {},
                        ensure_ascii=False,
                    ),
                    json.dumps(
                        {
                            **{
                                k: v
                                for k, v in document.metadata.items()
                                if k != "page_extractions"
                            },
                            **(
                                {"previous_names": list(dict.fromkeys(previous_names))}
                                if previous_names
                                else {}
                            ),
                        },
                        ensure_ascii=False,
                    ),
                    pipeline_version,
                    source_content,
                ),
            )
            db.executemany(
                """INSERT INTO semantic_analyses
                (document_id, cache_key, model, status, payload, created_at)
                VALUES (?, ?, ?, ?, ?, ?)""",
                [
                    (document_id, row["cache_key"], row["model"], row["status"],
                     row["payload"], row["created_at"])
                    for row in kept_analyses
                ],
            )  # fmt: skip
            pages: dict[int, list] = {}
            for block in document.blocks:
                if block.page is not None:
                    pages.setdefault(block.page, []).append(block)
            total_pages = int(document.metadata.get("total_pdf_pages") or max(pages, default=0))
            page_extractions = document.metadata.get("page_extractions", {})
            rows = []
            for page_number in range(1, total_pages + 1):
                blocks = pages.get(page_number, [])
                record = page_extractions.get(page_number) or page_extractions.get(
                    str(page_number), {}
                )
                # display_text is the exact string that chunk source_spans index into.
                display = "\n".join(block.text for block in blocks)
                retrieval = record.get("normalized_retrieval_text") or normalize_for_search(display)
                rows.append(
                    (
                        document_id,
                        page_number,
                        "\n".join(
                            block.raw_text if block.raw_text is not None else block.text
                            for block in blocks
                        ),
                        display,
                        retrieval,
                        record.get("raw_native_text", ""),
                        record.get("raw_ocr_text", ""),
                        record.get("selected_display_text", display),
                        retrieval,
                        record.get("extraction_engine", "native"),
                        record.get("reconstructed_native_text", ""),
                        json.dumps(
                            {
                                "blocks": [
                                    {
                                        "kind": block.kind,
                                        "bbox": block.metadata.get("bbox"),
                                        "span": (block.metadata.get("source_spans") or [None])[0],
                                        "reasons": block.metadata.get("classification_reasons"),
                                    }
                                    for block in blocks
                                ],
                                "ocr_candidate": page_number
                                in document.metadata.get("ocr_candidate_pages", ()),
                                "blank": page_number in document.metadata.get("blank_pages", ()),
                                "failed": page_number in document.metadata.get("failed_pages", ()),
                                "unresolved": page_number
                                in document.metadata.get("unresolved_pages", ()),
                                "extraction": {
                                    key: value
                                    for key, value in record.items()
                                    if key
                                    not in {
                                        "raw_native_text",
                                        "raw_ocr_text",
                                        "selected_display_text",
                                        "normalized_retrieval_text",
                                        "reconstructed_native_text",
                                    }
                                },
                            },
                            ensure_ascii=False,
                        ),
                    )
                )
            db.executemany(
                """INSERT INTO document_pages
                (document_id, page_number, raw_text, display_text, retrieval_text,
                 raw_native_text, raw_ocr_text, validated_display_text,
                 retrieval_normalized_text, extraction_engine, reconstructed_native_text,
                 metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                rows,
            )
            db.executemany(
                """
                INSERT INTO chunks
                (id, document_id, position, text, normalized_text, page_start,
                 page_end, section, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        chunk.id,
                        chunk.document_id,
                        chunk.position,
                        chunk.text,
                        chunk.normalized_text,
                        chunk.page_start,
                        chunk.page_end,
                        chunk.section,
                        json.dumps(chunk.metadata, ensure_ascii=False),
                    )
                    for chunk in chunks
                ],
            )
            db.executemany(
                "INSERT INTO chunks_fts(chunk_id, normalized_text) VALUES (?, ?)",
                [(chunk.id, expand_clitics(chunk.normalized_text)) for chunk in chunks],
            )

    def sparse_search(
        self, normalized_query: str, limit: int = 10, document_id: str | None = None
    ) -> list[tuple[str, float]]:
        # Quote tokens independently: robust for Arabic punctuation and avoids FTS syntax injection.
        words = [token for token in normalized_query.split() if token]
        expanded = [form for word in words for form in (word, *clitic_variants(word))]
        tokens = [token.replace('"', '""') for token in dict.fromkeys(expanded)]
        if not tokens:
            return []
        expression = " OR ".join(f'"{token}"' for token in tokens[:30])
        with self.connect() as db:
            if document_id:
                rows = db.execute(
                    """
                    SELECT chunks_fts.chunk_id, bm25(chunks_fts) AS rank
                    FROM chunks_fts
                    JOIN chunks ON chunks.id = chunks_fts.chunk_id
                    WHERE chunks_fts MATCH ? AND chunks.document_id = ?
                    ORDER BY rank
                    LIMIT ?
                    """,
                    (expression, document_id, limit),
                ).fetchall()
            else:
                rows = db.execute(
                    """
                    SELECT chunk_id, bm25(chunks_fts) AS rank
                    FROM chunks_fts
                    WHERE chunks_fts MATCH ?
                    ORDER BY rank
                    LIMIT ?
                    """,
                    (expression, limit),
                ).fetchall()
        return [(row["chunk_id"], float(-row["rank"])) for row in rows]

    def chunks_by_ids(self, ids: list[str]) -> dict[str, sqlite3.Row]:
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        with self.connect() as db:
            rows = db.execute(
                f"""SELECT chunks.*, documents.name AS document_name
                FROM chunks JOIN documents ON documents.id = chunks.document_id
                WHERE chunks.id IN ({placeholders})""",  # noqa: S608
                ids,
            ).fetchall()
        return {row["id"]: row for row in rows}

    def document_count(self) -> int:
        with self.connect() as db:
            return int(db.execute("SELECT COUNT(*) FROM documents").fetchone()[0])

    def list_documents(self) -> list[dict[str, str]]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT id, name, language, chunk_strategy FROM documents ORDER BY created_at DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_document(self, document_id: str) -> bool:
        """Delete a document with its pages, chunks, analyses and FTS rows.

        Returns False when the document does not exist. Vectors live in Qdrant and are
        removed by ``DocumentPipeline.delete_document``.
        """
        with self.connect() as db:
            ids = [
                (row["id"],)
                for row in db.execute("SELECT id FROM chunks WHERE document_id = ?", (document_id,))
            ]
            db.executemany("DELETE FROM chunks_fts WHERE chunk_id = ?", ids)
            return db.execute("DELETE FROM documents WHERE id = ?", (document_id,)).rowcount > 0

    def document_record(self, document_id: str) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
        if row is None:
            return None
        result = dict(row)
        for key in ("strategy_reasons", "key_concepts", "semantic_summary", "document_metadata"):
            result[key] = json.loads(result.get(key) or "{}")
        return result

    def preceding_chunks(self, chunk_id: str, count: int) -> list[sqlite3.Row]:
        """Up to ``count`` chunks immediately before ``chunk_id`` in its document, plus the
        chunk itself, in document order."""
        with self.connect() as db:
            return db.execute(
                """SELECT chunks.*, documents.name AS document_name
                FROM chunks JOIN documents ON documents.id = chunks.document_id
                JOIN chunks AS anchor ON anchor.id = ?
                WHERE chunks.document_id = anchor.document_id
                  AND chunks.position BETWEEN anchor.position - ? AND anchor.position
                ORDER BY chunks.position""",
                (chunk_id, count),
            ).fetchall()

    def document_chunks(self, document_id: str) -> list[sqlite3.Row]:
        with self.connect() as db:
            return db.execute(
                """SELECT chunks.*, documents.name AS document_name
                FROM chunks JOIN documents ON documents.id = chunks.document_id
                WHERE chunks.document_id = ? ORDER BY chunks.position""",
                (document_id,),
            ).fetchall()

    def document_pages(self, document_id: str) -> list[dict]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT * FROM document_pages WHERE document_id = ? ORDER BY page_number",
                (document_id,),
            ).fetchall()
        return [{**dict(row), "metadata": json.loads(row["metadata"] or "{}")} for row in rows]

    def page_representations(self, document_id: str, page_number: int) -> dict[str, str] | None:
        """Return the explicit text contract for one physical page."""
        page = next(
            (
                item
                for item in self.document_pages(document_id)
                if item["page_number"] == page_number
            ),
            None,
        )
        if page is None:
            return None
        source = page.get("validated_display_text") or page.get("display_text") or ""
        retrieval = page.get("retrieval_normalized_text") or page.get("retrieval_text") or ""
        return {
            "raw_text": page.get("raw_native_text") or page.get("raw_text") or "",
            "source_text": source,
            "display_text": source,
            "retrieval_text": retrieval,
            "reading_text": source,
        }

    def update_key_concepts(self, document_id: str, concepts: tuple[str, ...]) -> None:
        """Refresh derived analysis only; source text, spans, chunks and vectors are untouched."""
        with self.connect() as db:
            db.execute(
                "UPDATE documents SET key_concepts = ? WHERE id = ?",
                (json.dumps(concepts, ensure_ascii=False), document_id),
            )

    # ------------------------------------------------------- semantic analysis cache
    def save_semantic_analysis(
        self, document_id: str, cache_key: str, model: str, status: str, payload: dict
    ) -> None:
        """Store a document-level analysis under its cache key and expose the latest
        successful one as the document's ``semantic_summary``."""
        encoded = json.dumps(payload, ensure_ascii=False)
        with self.connect() as db:
            db.execute(
                """INSERT OR REPLACE INTO semantic_analyses
                (document_id, cache_key, model, status, payload) VALUES (?, ?, ?, ?, ?)""",
                (document_id, cache_key, model, status, encoded),
            )
            db.execute(
                "UPDATE documents SET semantic_summary = ? WHERE id = ?", (encoded, document_id)
            )

    def expose_semantic_summary(self, document_id: str, payload: dict) -> None:
        """Show a cached analysis as the document's ``semantic_summary`` (no new row)."""
        with self.connect() as db:
            db.execute(
                "UPDATE documents SET semantic_summary = ? WHERE id = ?",
                (json.dumps(payload, ensure_ascii=False), document_id),
            )

    def load_semantic_analysis(self, document_id: str, cache_key: str) -> dict | None:
        with self.connect() as db:
            row = db.execute(
                """SELECT payload, created_at FROM semantic_analyses
                WHERE document_id = ? AND cache_key = ?""",
                (document_id, cache_key),
            ).fetchone()
        if row is None:
            return None
        return {**json.loads(row["payload"]), "cached_at": row["created_at"]}

    def chunk_count(self, document_id: str) -> int:
        with self.connect() as db:
            return int(
                db.execute(
                    "SELECT COUNT(*) FROM chunks WHERE document_id = ?", (document_id,)
                ).fetchone()[0]
            )

    def find_document(self, *, sha256: str | None = None, name: str | None = None) -> dict | None:
        with self.connect() as db:
            row = None
            if sha256:
                row = db.execute(
                    "SELECT id, name, sha256, pipeline_version FROM documents WHERE sha256 = ?",
                    (sha256,),
                ).fetchone()
            if row is None and name:
                row = db.execute(
                    """SELECT id, name, sha256, pipeline_version FROM documents
                    WHERE name = ? ORDER BY created_at DESC""",
                    (name,),
                ).fetchone()
        return dict(row) if row else None

    def source_content(self, document_id: str) -> bytes | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT source_content FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
        return bytes(row[0]) if row and row[0] is not None else None

    def all_chunk_texts(self) -> list[str]:
        with self.connect() as db:
            rows = db.execute("SELECT text FROM chunks ORDER BY document_id, position").fetchall()
        return [str(row["text"]) for row in rows]


class VectorStore:
    collection_name = "document_chunks"

    def __init__(self, dimension: int) -> None:
        url = os.getenv("QDRANT_URL")
        if url:
            self.client = QdrantClient(url=url, api_key=os.getenv("QDRANT_API_KEY"))
            host = urlparse(url).hostname or ""
            # Backend description for health checks; never includes the API key.
            self.backend = "cloud" if host.endswith(".cloud.qdrant.io") else "server"
            self.location = f"{urlparse(url).scheme}://{host}"
            self.api_key_configured = bool(os.getenv("QDRANT_API_KEY"))
        else:
            path = Path(os.getenv("QDRANT_PATH", "data/qdrant"))
            path.parent.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(path))
            self.backend = "embedded"
            self.location = str(path.resolve())
            self.api_key_configured = False
        self.dimension = dimension
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
            )
        if self.backend != "embedded":
            self.ensure_payload_indexes()

    def ensure_payload_indexes(self) -> None:
        """Index the payload field used in filters (delete, scroll, per-document search).

        Qdrant Cloud (strict mode) rejects filtered requests on unindexed fields with
        ``400 Index required but not found for "document_id"``. Embedded Qdrant does not
        use payload indexes, so this is only called for server/cloud backends.
        """
        schema = self.client.get_collection(self.collection_name).payload_schema or {}
        if "document_id" not in schema:
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name="document_id",
                field_schema=models.PayloadSchemaType.KEYWORD,
                wait=True,
            )

    def upsert(self, chunks: list[Chunk], vectors) -> None:
        points = [
            models.PointStruct(
                id=chunk.id,
                vector=vector.tolist(),
                payload={
                    "chunk_id": chunk.id,
                    "document_id": chunk.document_id,
                    "position": chunk.position,
                    "language": chunk.metadata.get("language"),
                },
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        self.client.upsert(self.collection_name, points=points, wait=True)

    def delete_document(self, document_id: str) -> None:
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_id", match=models.MatchValue(value=document_id)
                        )
                    ]
                )
            ),
            wait=True,
        )

    def point_ids(self, document_id: str) -> set[str]:
        """IDs of every vector stored for a document (used to verify reprocessing)."""
        ids: set[str] = set()
        offset = None
        query_filter = models.Filter(
            must=[
                models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))
            ]
        )
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=query_filter,
                limit=256,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            ids.update(str(point.id) for point in points)
            if offset is None:
                return ids

    def all_point_payloads(self) -> dict[str, dict]:
        """Every point id with its payload (no vectors), for consistency checks."""
        points_by_id: dict[str, dict] = {}
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=512,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            points_by_id.update({str(point.id): dict(point.payload or {}) for point in points})
            if offset is None:
                return points_by_id

    def search(
        self, vector, limit: int = 10, document_id: str | None = None
    ) -> list[tuple[str, float]]:
        query_filter = None
        if document_id:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id", match=models.MatchValue(value=document_id)
                    )
                ]
            )
        points = self.client.query_points(
            collection_name=self.collection_name,
            query=vector.tolist(),
            limit=limit,
            with_payload=True,
            query_filter=query_filter,
        ).points
        return [(str(point.payload["chunk_id"]), float(point.score)) for point in points]
