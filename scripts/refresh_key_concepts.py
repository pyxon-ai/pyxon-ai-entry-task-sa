"""Refresh derived keywords from validated stored page text without re-extraction."""

from __future__ import annotations

import json
import os
from pathlib import Path

from pyxon_parser.analysis import ContentAnalyzer
from pyxon_parser.models import ParsedDocument, TextBlock
from pyxon_parser.storage import SQLStore


def main() -> None:
    store = SQLStore(Path(os.getenv("SQLITE_PATH", "data/pyxon.db")))
    for record in store.list_documents():
        pages = store.document_pages(record["id"])
        blocks = [
            TextBlock(
                page.get("validated_display_text") or page.get("display_text") or "",
                page=int(page["page_number"]),
            )
            for page in pages
            if (page.get("validated_display_text") or page.get("display_text") or "").strip()
        ]
        if not blocks:
            continue
        document = ParsedDocument(record["name"], "stored/source", blocks, record["id"])
        concepts = ContentAnalyzer().analyze(document).key_concepts
        store.update_key_concepts(record["id"], concepts)
        print(json.dumps({"document": record["name"], "concepts": concepts}, ensure_ascii=True))


if __name__ == "__main__":
    main()
