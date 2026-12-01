# ruff: noqa: E501, B007 - one-off audit harness (see benchmarks/audit_2026-12-01/README.md)
"""SQL + Qdrant audit on the isolated store created by audit_formats.py (never the live store).

Usage: python audit_db.py <formats.json> <audit_dir> <out_json>
"""

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, "src")
formats = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
A = Path(sys.argv[2])
out = Path(sys.argv[3])
WORK = Path(formats["work_dir"])
os.environ["QDRANT_URL"] = ""
os.environ["QDRANT_PATH"] = str(WORK / "qdrant")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from pyxon_parser.embeddings import MultilingualEmbedder  # noqa: E402
from pyxon_parser.health import database_health  # noqa: E402
from pyxon_parser.pipeline import DocumentPipeline, IngestionError  # noqa: E402
from pyxon_parser.semantic import SemanticAnalyzer  # noqa: E402
from pyxon_parser.storage import SQLStore, VectorStore  # noqa: E402

report = {}
embedder = MultilingualEmbedder()
sql = SQLStore(WORK / "audit.db")

# --- 1. Restart persistence: a NEW process opens the store written earlier and searches it.
started = time.perf_counter()
vectors = VectorStore(embedder.dimension)
report["reopen_ms"] = round((time.perf_counter() - started) * 1000, 1)
health = database_health(sql, vectors, embedder)
report["after_restart"] = {
    k: health.get(k)
    for k in (
        "vector_count",
        "sql_chunks",
        "sql_documents",
        "sync_status",
        "vector_size",
        "distance",
    )
}
report["after_restart"]["search_test"] = {
    k: (health.get("search_test") or {}).get(k)
    for k in (
        "passed",
        "self_retrieved_rank",
        "all_hits_in_sql",
        "qdrant_search_ms",
        "probe_document",
    )
}
pipeline = DocumentPipeline(
    embedder=embedder, sql=sql, vectors=vectors, semantic_analyzer=SemanticAnalyzer(model="")
)
# Diacritic-insensitive retrieval, same document, vocalized vs plain query.
doc_id = sql.find_document(name="ar_vocalized.txt")["id"]
pairs = [
    ("مَاذَا اشْتَرَى سَلِيمٌ مِنَ السُّوقِ؟", "ماذا اشترى سليم من السوق؟"),
    ("كِتَابُ النُّجُومِ", "كتاب النجوم"),
]
report["diacritic_queries"] = []
for vocal, plain in pairs:
    row = {}
    for label, query in (("vocalized", vocal), ("plain", plain)):
        for strategy in ("dense", "sparse", "hybrid"):
            res = pipeline.search(query, limit=3, strategy=strategy)
            row[f"{label}_{strategy}_top_doc_ok"] = bool(res) and res[0].document_id == doc_id
            row[f"{label}_{strategy}_top_chunk"] = res[0].chunk_id[:8] if res else None
    row["stored_text_keeps_harakat"] = "سَلِيمٌ" in (sql.document_chunks(doc_id)[0]["text"])
    row["query"] = plain
    report["diacritic_queries"].append(row)

# --- 2. Structured SQL queries (the kind of relational questions the README asks for).
with sql.connect() as db:
    q = lambda s, *a: [dict(r) for r in db.execute(s, a).fetchall()]  # noqa: E731
    report["sql"] = {
        "tables": [
            r["name"]
            for r in q(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'chunks_fts_%' ORDER BY 1"
            )
        ],
        "indexes": [
            r["name"] for r in q("SELECT name FROM sqlite_master WHERE type='index' ORDER BY 1")
        ],
        "foreign_keys_chunks": q("PRAGMA foreign_key_list(chunks)"),
        "foreign_keys_pages": q("PRAGMA foreign_key_list(document_pages)"),
        "integrity_check": q("PRAGMA integrity_check"),
        "fk_violations": q("PRAGMA foreign_key_check"),
        "documents_by_language": q("SELECT language, COUNT(*) n FROM documents GROUP BY language"),
        "documents_by_media_type": q(
            "SELECT media_type, COUNT(*) n FROM documents GROUP BY media_type"
        ),
        "documents_by_semantic_type": q(
            "SELECT json_extract(semantic_summary,'$.document_type') document_type, COUNT(*) n FROM documents GROUP BY 1"
        ),
        "strategy_stats": q(
            "SELECT d.chunk_strategy, COUNT(DISTINCT d.id) docs, COUNT(c.id) chunks, ROUND(AVG(LENGTH(c.text))) avg_chars FROM documents d LEFT JOIN chunks c ON c.document_id=d.id GROUP BY 1"
        ),
        "chunks_of_one_document": q(
            "SELECT c.position, c.page_start, c.page_end, c.section, LENGTH(c.text) chars FROM chunks c JOIN documents d ON d.id=c.document_id WHERE d.name='reg_rabbit.pdf' ORDER BY c.position LIMIT 5"
        ),
        "chunks_on_page_7_of_king": q(
            "SELECT c.position, c.page_start, c.page_end FROM chunks c JOIN documents d ON d.id=c.document_id WHERE d.name='reg_king.pdf' AND 7 BETWEEN c.page_start AND c.page_end"
        ),
        "chunks_in_section": q(
            "SELECT COUNT(*) n, c.section FROM chunks c JOIN documents d ON d.id=c.document_id WHERE d.name='mixed_ar_en.docx' GROUP BY c.section"
        ),
        "document_metadata_sample": q(
            "SELECT name, json_extract(document_metadata,'$.total_pdf_pages') pdf_pages, json_extract(document_metadata,'$.parsing_duration_ms') parse_ms, pipeline_version FROM documents WHERE name='reg_rabbit.pdf'"
        ),
        "page_rows": q("SELECT COUNT(*) n FROM document_pages"),
        "documents_columns": [r["name"] for r in q("PRAGMA table_info(documents)")],
        "chunks_columns": [r["name"] for r in q("PRAGMA table_info(chunks)")],
        "pages_columns": [r["name"] for r in q("PRAGMA table_info(document_pages)")],
    }

# --- 3. Duplicate ingestion / idempotent reprocessing.
path = A / "docs/en_technical.txt"
before = health["vector_count"], health["sql_chunks"], health["sql_documents"]
first_ids = None
for attempt in range(2):
    result = pipeline.ingest(path.name, path.read_bytes())
    ids = sorted(str(r["id"]) for r in sql.document_chunks(result.document_id))
    first_ids = first_ids or ids
h = database_health(sql, vectors, embedder, search_test=False)
report["duplicate_upload"] = {
    "before(vectors,chunks,docs)": before,
    "after_two_reuploads": (h["vector_count"], h["sql_chunks"], h["sql_documents"]),
    "same_chunk_ids": ids == first_ids,
    "sync_status": h["sync_status"],
}
# Same content, different file name -> deduplicated by sha256?
result_renamed = pipeline.ingest("renamed_copy.txt", path.read_bytes())
h = database_health(sql, vectors, embedder, search_test=False)
report["duplicate_upload"]["renamed_same_bytes"] = {
    "document_id_same": result_renamed.document_id == result.document_id,
    "docs_after": h["sql_documents"],
    "stored_name": sql.document_record(result.document_id)["name"],
}


# --- 4. SQL succeeds, Qdrant fails -> what is left, and does a retry recover?
class FailingVectors:
    def __init__(self, inner):
        self.inner = inner
        self.collection_name = inner.collection_name
        self.client = inner.client

    def delete_document(self, document_id):
        self.inner.delete_document(document_id)

    def upsert(self, chunks, vectors):
        raise ConnectionError("simulated Qdrant outage")

    def point_ids(self, document_id):
        return self.inner.point_ids(document_id)


new_doc = A / "docs/en_scientific.txt"
failing = DocumentPipeline(
    embedder=embedder,
    sql=sql,
    vectors=FailingVectors(vectors),
    semantic_analyzer=SemanticAnalyzer(model=""),
)
existing = sql.find_document(name="en_scientific.txt")
try:
    failing.ingest(
        "fresh_" + new_doc.name, new_doc.read_bytes() + b"\n\nAppendix: extra line for a new hash."
    )
    outcome = "no error"
except IngestionError as error:
    outcome = f"IngestionError at stage {error.stage}"
h = database_health(sql, vectors, embedder, search_test=False)
report["qdrant_failure_after_sql"] = {
    "raised": outcome,
    "sql_document_kept": sql.find_document(name="fresh_" + new_doc.name) is not None,
    "missing_vectors_detected": h["missing_vectors"],
    "sync_status": h["sync_status"],
}
pipeline.ingest(
    "fresh_" + new_doc.name, new_doc.read_bytes() + b"\n\nAppendix: extra line for a new hash."
)
h = database_health(sql, vectors, embedder, search_test=False)
report["qdrant_failure_after_sql"]["after_retry"] = {
    "missing_vectors": h["missing_vectors"],
    "sync_status": h["sync_status"],
}
report["existing_doc_untouched"] = (
    existing is not None and sql.find_document(name="en_scientific.txt") is not None
)

# --- 5. Delete a document and check both stores.
target = sql.find_document(name="renamed_copy.txt") or sql.find_document(name="en_technical.txt")
has_delete = hasattr(sql, "delete_document")
report["delete_document_api"] = {"sql_delete_method": has_delete}
if has_delete:
    sql.delete_document(target["id"])
    vectors.delete_document(target["id"])
    h = database_health(sql, vectors, embedder, search_test=False)
    report["delete_document_api"].update(
        sync_after=h["sync_status"], orphaned=h["orphaned_vectors"], missing=h["missing_vectors"]
    )

out.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, default=str)[:6000])
vectors.client.close()
