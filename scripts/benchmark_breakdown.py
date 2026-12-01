"""Break a rag_benchmark report down by category, language, question type, vocalization
and split.

Usage:
    python scripts/benchmark_breakdown.py <report.json> <out.json> [--mode hybrid_reranked]

Metrics are means over the items of each group that have a defined value (retrieval:
ranking-evaluable items only; answers: answerable or unanswerable items as applicable).
Vocalization is a property of the source document, read from the dataset definitions
("vocalized" in the dataset's description or category); nothing is inferred from scores.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

METRICS = (
    "precision_at_1",
    "precision_at_3",
    "precision_at_5",
    "recall_at_5",
    "hit_rate_at_1",
    "hit_rate_at_3",
    "hit_rate_at_5",
    "hit_rate_at_10",
    "mrr",
    "ndcg_at_10",
)


def vocalized_datasets(dataset_dir: Path) -> set[str]:
    names = set()
    for path in dataset_dir.glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        text = f"{data.get('category', '')} {data.get('description', '')}".lower()
        if "vocalized" in text or "vocalised" in text:
            names.add(data["dataset"])
    return names


def _mean(values):
    values = [v for v in values if v is not None]
    return {"mean": round(statistics.fmean(values), 4), "n": len(values)} if values else None


def breakdown(run: dict, mode: str, vocalized: set[str]) -> dict:
    groups: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for item in run["items"]:
        keys = {
            "category": item["category"],
            "language": item["language"],
            "type": item["type"],
            "split": item["split"],
            "vocalization": "vocalized" if item["dataset"] in vocalized else "plain",
        }
        for axis, value in keys.items():
            groups[axis][value].append(item)
    result: dict = {}
    for axis, values in groups.items():
        result[axis] = {}
        for value, items in sorted(values.items()):
            metrics = [item["retrieval"].get(mode, {}).get("metrics", {}) for item in items]
            evaluations = [item.get("evaluation") or {} for item in items]
            result[axis][value] = {
                "items": len(items),
                "retrieval": {
                    name: _mean([m.get(name) for m in metrics if m.get("mrr") is not None])
                    for name in METRICS
                },
                "answers": {
                    name: _mean([e.get(name) for e in evaluations if e])
                    for name in ("correct", "grounded_correct", "citation_accuracy")
                },
                "failures": dict(
                    sorted(
                        {
                            f: sum(item.get("failure") == f for item in items)
                            for f in {item.get("failure") for item in items}
                        }.items()
                    )
                ),
            }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", default="hybrid_reranked")
    parser.add_argument("--datasets", type=Path, default=Path("benchmarks/datasets"))
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    vocalized = vocalized_datasets(args.datasets)
    out = {
        "source_report": args.report.name,
        "mode": args.mode,
        "vocalized_datasets": sorted(vocalized),
        "runs": {
            name: breakdown(run, args.mode, vocalized) for name, run in report["runs"].items()
        },
    }
    args.output.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
