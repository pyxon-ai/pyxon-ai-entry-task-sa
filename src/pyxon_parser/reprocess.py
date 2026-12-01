"""Versioned, idempotent reprocessing of stored documents.

    python -m pyxon_parser.reprocess --list
    python -m pyxon_parser.reprocess --all-pdf [--mode auto] [--ocr nuqta] [--force]
    python -m pyxon_parser.reprocess --document <id-or-name> [--source path.pdf]

For each selected document the original bytes are taken from SQLite
(``documents.source_content``) or from ``--source`` files matched by SHA-256.
The document is re-extracted, re-classified, re-chunked and re-embedded with
the current pipeline; its SQL rows are replaced and its old Qdrant vectors
deleted before the new ones are written (document ids derive from the file
hash, so the id is stable). Documents already at the current pipeline version
are skipped unless ``--force``. Documents that are not selected are never
touched. After each document the command verifies that SQL chunk ids and
Qdrant point ids match exactly, that every content page is covered by a chunk
and that chunk provenance validates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from .extraction import AdaptivePageExtractor, provider_from_config
from .parsers import DocumentParser
from .pipeline import DocumentPipeline


def _sources(paths: list[str]) -> dict[str, tuple[str, bytes]]:
    found: dict[str, tuple[str, bytes]] = {}
    for item in paths:
        path = Path(item)
        for file in path.rglob("*.pdf") if path.is_dir() else [path]:
            content = file.read_bytes()
            found[hashlib.sha256(content).hexdigest()] = (file.name, content)
    return found


def verify(pipeline: DocumentPipeline, document_id: str, result) -> dict:
    chunk_ids = {row["id"] for row in pipeline.sql.document_chunks(document_id)}
    vector_ids = (
        pipeline.vectors.point_ids(document_id) if hasattr(pipeline.vectors, "point_ids") else None
    )
    diagnostics = result.processing_diagnostics
    provenance = diagnostics.get("provenance_validation", {})
    report = {
        "chunks_in_sql": len(chunk_ids),
        "vectors_in_qdrant": None if vector_ids is None else len(vector_ids),
        "obsolete_vectors": None if vector_ids is None else len(vector_ids - chunk_ids),
        "chunks_without_vector": None if vector_ids is None else len(chunk_ids - vector_ids),
        "pages_with_text": result.pages_with_extracted_text,
        "uncovered_content_pages": provenance.get("uncovered_content_pages"),
        "provenance_valid": provenance.get("valid"),
        "ocr_pages": list(result.ocr_processed_pages),
        "unresolved_pages": list(diagnostics.get("unresolved_pages", ())),
    }
    report["ok"] = bool(provenance.get("valid") and (vector_ids is None or vector_ids == chunk_ids))
    return report


def main(argv: list[str] | None = None) -> int:
    args = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    target = args.add_mutually_exclusive_group(required=True)
    target.add_argument("--list", action="store_true", help="list stored documents and versions")
    target.add_argument("--all-pdf", action="store_true", help="reprocess every stored PDF")
    target.add_argument("--document", action="append", help="document id or exact name")
    args.add_argument("--source", action="append", default=[], help="PDF file or folder")
    args.add_argument("--mode", default="auto", choices=("native", "ocr", "auto", "compare"))
    args.add_argument("--ocr", default="native", help="OCR provider (native, nuqta, ...)")
    args.add_argument("--device", default="auto")
    args.add_argument("--dpi", type=int, default=300, choices=(200, 250, 300))
    args.add_argument("--force", action="store_true", help="reprocess even if up to date")
    args.add_argument("--dry-run", action="store_true")
    options = args.parse_args(argv)

    parser = DocumentParser(
        AdaptivePageExtractor(
            provider_from_config(options.ocr, device=options.device),
            dpi=options.dpi,
            mode=options.mode,
        )
    )
    pipeline = DocumentPipeline(parser=parser)
    records = [pipeline.sql.document_record(row["id"]) for row in pipeline.sql.list_documents()]
    if options.list:
        for record in records:
            print(
                json.dumps(
                    {
                        "id": record["id"],
                        "name": record["name"],
                        "pipeline_version": record.get("pipeline_version"),
                        "current": record.get("pipeline_version") == pipeline.PIPELINE_VERSION,
                        "has_source": pipeline.sql.source_content(record["id"]) is not None,
                    },
                    ensure_ascii=False,
                )
            )
        return 0

    if options.all_pdf:
        selected = [r for r in records if r["media_type"] == "application/pdf"]
    else:
        wanted = set(options.document)
        selected = [r for r in records if r["id"] in wanted or r["name"] in wanted]
        missing = wanted - {r["id"] for r in selected} - {r["name"] for r in selected}
        if missing:
            print(f"unknown documents: {sorted(missing)}", file=sys.stderr)
            return 2
    external = _sources(options.source)
    failures = 0
    for record in selected:
        label = f"{record['name']} ({record['id'][:8]})"
        if record.get("pipeline_version") == pipeline.PIPELINE_VERSION and not options.force:
            print(f"skip   {label}: already at {pipeline.PIPELINE_VERSION}")
            continue
        content = pipeline.sql.source_content(record["id"])
        if content is None and record["sha256"] in external:
            content = external[record["sha256"]][1]
        if content is None:
            print(f"error  {label}: original bytes not stored; pass --source", file=sys.stderr)
            failures += 1
            continue
        if hashlib.sha256(content).hexdigest() != record["sha256"]:
            print(f"error  {label}: source hash mismatch", file=sys.stderr)
            failures += 1
            continue
        if options.dry_run:
            print(
                f"would  {label}: {record.get('pipeline_version')} -> {pipeline.PIPELINE_VERSION}"
            )
            continue
        result = pipeline.ingest(record["name"], content, extraction_mode=options.mode)
        report = verify(pipeline, result.document_id, result)
        failures += not report["ok"]
        print(
            ("done   " if report["ok"] else "FAILED ") + label,
            json.dumps(report, ensure_ascii=False),
        )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
