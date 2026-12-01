"""Score predictions.jsonl against ground_truth/ per split and write results.json.

Splits: development pages (used for DPI choice and adjudication) and held-out
pages. For the held-out comparison every engine is scored on the same pages:
``heldout_all`` (all native engines, 7 pages) and ``heldout_ocr_subset`` (only
the held-out pages on which OCR actually ran).
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from pyxon_parser.ocr_eval import evaluate_transcription  # noqa: E402

DEV = ["gazelles_15", "king_15", "stable_15"]
HELDOUT = ["gazelles_7", "gazelles_27", "king_9", "king_20", "stable_7", "stable_23", "rabbit_8"]
COLS = [
    "cer_with_diacritics",
    "cer_without_diacritics",
    "wer_with_diacritics",
    "wer_without_diacritics",
    "word_boundary_precision",
    "word_boundary_recall",
    "der",
    "mark_recall",
    "invented_marks_per_100_letters",
    "missing_text_rate",
    "hallucinated_text_rate",
    "reading_order_error",
    "seconds_per_page",
    "detached_marks",
    "duplicate_marks",
    "combining_order_violations",
]


def main() -> None:
    rows = [json.loads(x) for x in (HERE / "predictions.jsonl").read_text("utf-8").splitlines()]
    scored: dict[str, dict[str, dict]] = {}
    for row in rows:
        if "text" not in row:
            continue
        reference = (HERE / "ground_truth" / f"{row['page_id']}.txt").read_text("utf-8")
        metrics = evaluate_transcription(reference, row["text"])
        metrics["seconds_per_page"] = row["elapsed_ms"] / 1000
        scored.setdefault(row["engine"], {})[row["page_id"]] = metrics
    ocr_heldout = sorted(
        {p for e, pages in scored.items() if e.startswith("nuqta") for p in pages if p in HELDOUT}
    )

    def split(pages: list[str]) -> dict:
        result = {}
        for engine, per_page in sorted(scored.items()):
            chosen = [per_page[p] for p in pages if p in per_page]
            if len(chosen) != len(pages):
                continue  # only engines scored on every page of the split
            result[engine] = {
                "pages": len(chosen),
                **{c: round(statistics.fmean(m[c] for m in chosen), 4) for c in COLS},
            }
        return result

    report = {
        "ground_truth": (
            "AI-assisted transcription from page images, not human-verified; "
            "dev pages adjudicated (ADJUDICATION.md), held-out pages not"
        ),
        "hardware": "CPU only (12 threads, 16 GB RAM); OCR fp32 on CPU",
        "splits": {
            "development": {"pages": DEV, "engines": split(DEV)},
            "heldout_all": {"pages": HELDOUT, "engines": split(HELDOUT)},
            "heldout_ocr_subset": {"pages": ocr_heldout, "engines": split(ocr_heldout)},
        },
        "per_page": scored,
    }
    (HERE / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), "utf-8")
    for name, data in report["splits"].items():
        print(f"\n## {name} ({', '.join(data['pages'])})")
        print("| engine | n | " + " | ".join(COLS) + " |")
        print("|---|---:|" + "---:|" * len(COLS))
        for engine, agg in data["engines"].items():
            values = " | ".join(f"{agg[c]:.4f}" for c in COLS)
            print(f"| {engine} | {agg['pages']} | {values} |")


if __name__ == "__main__":
    main()
