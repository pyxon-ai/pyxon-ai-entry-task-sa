from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import threading
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .arabic import normalize_for_search, strip_diacritics

if TYPE_CHECKING:
    from .pipeline import DocumentPipeline


def process_rss_mb() -> float | None:
    """Resident memory of this process in MiB (model weights included); None without psutil."""
    try:
        import psutil
    except ImportError:
        return None
    return psutil.Process().memory_info().rss / (1024 * 1024)


class RssPeak:
    """Sample process RSS in a background thread; ``peak_mb`` is the maximum seen.

    tracemalloc only sees Python allocations, not the PyTorch/ONNX buffers that
    hold the embedding model, so it under-reports real memory by ~1000x here.
    """

    def __init__(self, interval_s: float = 0.02) -> None:
        self.interval_s = interval_s
        self.peak_mb: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> None:
        while True:
            current = process_rss_mb()
            if current is None:
                return
            self.peak_mb = max(self.peak_mb or 0.0, current)
            if self._stop.wait(self.interval_s):
                return

    def __enter__(self) -> RssPeak:
        self.peak_mb = process_rss_mb()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()


@dataclass(frozen=True)
class BenchmarkCase:
    query: str
    relevant_terms: tuple[str, ...]
    language: str
    answerable: bool = True


DEFAULT_CASES = (
    BenchmarkCase("ما عاصمة المملكة العربية السعودية؟", ("الرياض",), "ar"),
    BenchmarkCase("أين تقع الرِّياضُ؟", ("الرياض", "السعودية"), "ar-diacritics"),
    BenchmarkCase("What database is used for vectors?", ("qdrant", "vector"), "en"),
    BenchmarkCase("كيف يُحافَظ على التَّشكيل؟", ("التشكيل", "الحركات", "النص الأصلي"), "ar"),
)


def _relevant(text: str, terms: tuple[str, ...]) -> bool:
    normalized = normalize_for_search(text)
    return any(normalize_for_search(term) in normalized for term in terms)


def precision_at_k(flags: list[bool], k: int) -> float:
    selected = flags[:k]
    return sum(selected) / k if k else 0.0


def recall_at_k(flags: list[bool], k: int) -> float:
    # Each benchmark case defines one relevant information need.
    return 1.0 if any(flags[:k]) else 0.0


def reciprocal_rank(flags: list[bool]) -> float:
    return next((1.0 / rank for rank, flag in enumerate(flags, 1) if flag), 0.0)


def ndcg_at_k(flags: list[bool], k: int) -> float:
    dcg = sum(
        (1.0 if flag else 0.0) / math.log2(rank + 1) for rank, flag in enumerate(flags[:k], 1)
    )
    relevant = sum(flags)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(relevant, k) + 1))
    return dcg / ideal if ideal else 0.0


def chunk_boundary_score(texts: list[str]) -> float:
    if not texts:
        return 0.0
    good = sum(text.rstrip().endswith((".", "!", "?", "؟", "؛", ":")) for text in texts)
    return good / len(texts)


def _edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for row, expected in enumerate(reference, 1):
        current = [row]
        for column, actual in enumerate(hypothesis, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (expected != actual),
                )
            )
        previous = current
    return previous[-1]


def character_error_rate(reference: str, hypothesis: str) -> float:
    return _edit_distance(list(reference), list(hypothesis)) / max(len(reference), 1)


def word_error_rate(reference: str, hypothesis: str) -> float:
    return _edit_distance(reference.split(), hypothesis.split()) / max(len(reference.split()), 1)


def whitespace_boundary_accuracy(reference: str, hypothesis: str) -> float:
    def boundaries(text: str) -> tuple[str, set[int]]:
        compact = []
        positions: set[int] = set()
        for char in text:
            if char.isspace():
                if compact:
                    positions.add(len(compact))
            else:
                compact.append(char)
        return "".join(compact), positions

    reference_text, expected = boundaries(reference)
    hypothesis_text, actual = boundaries(hypothesis)
    if reference_text != hypothesis_text:
        return 0.0
    return len(expected & actual) / max(len(expected | actual), 1)


def word_boundary_precision_recall(reference: str, hypothesis: str) -> tuple[float, float]:
    def boundaries(text: str) -> tuple[str, set[int]]:
        compact: list[str] = []
        positions: set[int] = set()
        for char in text:
            if char.isspace():
                if compact:
                    positions.add(len(compact))
            else:
                compact.append(char)
        return "".join(compact), positions

    expected_text, expected = boundaries(reference)
    actual_text, actual = boundaries(hypothesis)
    if expected_text != actual_text:
        return 0.0, 0.0
    true_positive = len(expected & actual)
    return true_positive / max(len(actual), 1), true_positive / max(len(expected), 1)


def diacritic_recognition_accuracy(reference: str, hypothesis: str) -> float:
    marks = "\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed"
    reference_marks = re.findall(f"[{marks}]", reference)
    hypothesis_marks = re.findall(f"[{marks}]", hypothesis)
    if not reference_marks:
        return 1.0 if not hypothesis_marks else 0.0
    return 1.0 - min(1.0, _edit_distance(reference_marks, hypothesis_marks) / len(reference_marks))


def reading_order_accuracy(reference: str, hypothesis: str) -> float:
    expected = [normalize_for_search(line) for line in reference.splitlines() if line.strip()]
    actual = [normalize_for_search(line) for line in hypothesis.splitlines() if line.strip()]
    if not expected:
        return 1.0 if not actual else 0.0
    return 1.0 - min(1.0, _edit_distance(expected, actual) / len(expected))


def evaluate_extraction_pair(
    reference: str,
    hypothesis: str,
    *,
    expected_pages: tuple[int, ...] = (),
    attributed_pages: tuple[int, ...] = (),
) -> dict[str, float]:
    boundary_precision, boundary_recall = word_boundary_precision_recall(reference, hypothesis)
    expected = set(expected_pages)
    attributed = set(attributed_pages)
    provenance = len(expected & attributed) / max(len(expected | attributed), 1)
    return {
        "cer_with_diacritics": character_error_rate(reference, hypothesis),
        "cer_without_diacritics": character_error_rate(
            strip_diacritics(reference), strip_diacritics(hypothesis)
        ),
        "wer": word_error_rate(reference, hypothesis),
        "word_boundary_precision": boundary_precision,
        "word_boundary_recall": boundary_recall,
        "diacritic_accuracy": diacritic_recognition_accuracy(reference, hypothesis),
        "reading_order_accuracy": reading_order_accuracy(reference, hypothesis),
        "content_coverage": max(0.0, 1.0 - character_error_rate(reference, hypothesis)),
        "page_provenance_accuracy": provenance,
    }


def evaluate_extraction_manifest(path: str | Path) -> dict:
    """Evaluate engine outputs against human-verified JSONL without inventing references."""
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    engines: dict[str, list[dict[str, float]]] = {}
    for row in rows:
        reference = str(row["reference_text"])
        expected_pages = tuple(int(page) for page in row.get("expected_pages", ()))
        for engine, prediction in row.get("predictions", {}).items():
            metrics = evaluate_extraction_pair(
                reference,
                str(prediction.get("text", "")),
                expected_pages=expected_pages,
                attributed_pages=tuple(int(page) for page in prediction.get("pages", ())),
            )
            metrics["processing_ms"] = float(prediction.get("processing_ms", 0.0))
            metrics["peak_memory_mb"] = float(prediction.get("peak_memory_mb", 0.0))
            engines.setdefault(engine, []).append(metrics)
    return {
        "dataset_pages": len(rows),
        "engines": {
            engine: {key: statistics.fmean(result[key] for result in results) for key in results[0]}
            for engine, results in engines.items()
            if results
        },
    }


def arabic_fragmentation_ratio(text: str) -> float:
    tokens = normalize_for_search(text).split()
    return sum(len(token) <= 1 for token in tokens) / len(tokens) if tokens else 0.0


def repeated_line_ratio(text: str) -> float:
    lines = [normalize_for_search(line) for line in text.splitlines() if line.strip()]
    return 1.0 - len(set(lines)) / len(lines) if lines else 0.0


def run_benchmark(
    pipeline: DocumentPipeline,
    cases: tuple[BenchmarkCase, ...] = DEFAULT_CASES,
    k: int = 5,
) -> dict:
    case_results = []
    rss_before = process_rss_mb()
    with RssPeak() as sampler:
        tracemalloc.start()
        for case in cases:
            started = time.perf_counter()
            results = pipeline.search(case.query, limit=k)
            elapsed_ms = (time.perf_counter() - started) * 1000
            flags = [_relevant(result.text, case.relevant_terms) for result in results]
            answer = pipeline.answer(case.query, results)
            normalized_answer = normalize_for_search(answer.text)
            answer_correct = (
                any(normalize_for_search(term) in normalized_answer for term in case.relevant_terms)
                if case.answerable
                else not answer.answerable
            )
            cited_flags = [
                flags[citation - 1] for citation in answer.citations if 1 <= citation <= len(flags)
            ]
            citation_accuracy = (
                sum(cited_flags) / len(cited_flags)
                if cited_flags
                else (1.0 if not answer.answerable else 0.0)
            )
            cited_text = " ".join(
                results[citation - 1].text
                for citation in answer.citations
                if 1 <= citation <= len(results)
            )
            answer_terms = {token for token in normalized_answer.split() if len(token) >= 3}
            groundedness = (
                sum(term in normalize_for_search(cited_text) for term in answer_terms)
                / len(answer_terms)
                if answer_terms and cited_text
                else (1.0 if not answer.answerable else 0.0)
            )
            case_results.append(
                {
                    "query": case.query,
                    "language": case.language,
                    "precision_at_k": precision_at_k(flags, k),
                    "recall_at_k": recall_at_k(flags, k),
                    "mrr": reciprocal_rank(flags),
                    "ndcg_at_k": ndcg_at_k(flags, k),
                    "latency_ms": elapsed_ms,
                    "retrieved": len(results),
                    "hit_rate_at_k": recall_at_k(flags, k),
                    "answer_accuracy": float(answer_correct),
                    "citation_accuracy": citation_accuracy,
                    "groundedness": groundedness,
                    "answerable": case.answerable,
                    "actual_answer": answer.text,
                }
            )
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    metrics = (
        "precision_at_k",
        "recall_at_k",
        "mrr",
        "ndcg_at_k",
        "latency_ms",
        "hit_rate_at_k",
        "answer_accuracy",
        "citation_accuracy",
        "groundedness",
    )
    aggregate = {
        metric: statistics.fmean(result[metric] for result in case_results) for metric in metrics
    }
    texts = pipeline.sql.all_chunk_texts()
    aggregate["chunk_boundary_score"] = chunk_boundary_score(texts)
    # Process RSS includes the loaded embedding model; the Python-heap figure is only
    # what the queries themselves allocated and must not be read as total memory.
    aggregate["process_rss_before_mb"] = rss_before
    aggregate["process_rss_peak_mb"] = sampler.peak_mb
    aggregate["python_heap_peak_during_queries_mb"] = peak / (1024 * 1024)
    aggregate["documents"] = pipeline.sql.document_count()
    aggregate["chunks"] = len(texts)
    unanswerable = [
        result["answer_accuracy"] for result in case_results if not result["answerable"]
    ]
    aggregate["unanswerable_question_accuracy"] = (
        statistics.fmean(unanswerable) if unanswerable else None
    )
    return {"k": k, "aggregate": aggregate, "cases": case_results}


def compare_retrieval_strategies(
    pipeline: DocumentPipeline,
    cases: tuple[BenchmarkCase, ...] = DEFAULT_CASES,
    k_values: tuple[int, ...] = (1, 3, 5, 10),
) -> dict:
    """Measure dense, sparse and hybrid retrieval on identical annotated cases."""
    report: dict[str, dict] = {}
    for strategy, rerank in (
        ("dense", False),
        ("sparse", False),
        ("hybrid", False),
        ("hybrid_reranked", True),
    ):
        search_strategy = "hybrid" if strategy == "hybrid_reranked" else strategy
        per_case = []
        for case in cases:
            started = time.perf_counter()
            results = pipeline.search(
                case.query,
                limit=max(k_values),
                strategy=search_strategy,
                rerank=rerank,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000
            flags = [_relevant(result.text, case.relevant_terms) for result in results]
            per_case.append(
                {
                    "query": case.query,
                    "latency_ms": elapsed_ms,
                    "mrr": reciprocal_rank(flags),
                    "ndcg_at_10": ndcg_at_k(flags, 10),
                    **{f"recall_at_{k}": recall_at_k(flags, k) for k in k_values},
                    **{f"precision_at_{k}": precision_at_k(flags, k) for k in k_values},
                }
            )
        numeric_keys = [key for key in per_case[0] if key != "query"] if per_case else []
        report[strategy] = {
            "aggregate": {
                key: statistics.fmean(case[key] for case in per_case) for key in numeric_keys
            },
            "cases": per_case,
        }
    return report


def main() -> int:
    from .pipeline import DocumentPipeline

    parser = argparse.ArgumentParser(description="Run retrieval and Arabic benchmark")
    parser.add_argument("--output", default="benchmarks/results.json")
    parser.add_argument(
        "--ocr-manifest",
        help="Evaluate a human-verified OCR JSONL manifest instead of retrieval",
    )
    parser.add_argument(
        "--seed-samples",
        action="store_true",
        help="Ingest the bundled Arabic and English sample corpus before evaluation",
    )
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.ocr_manifest:
        result = evaluate_extraction_manifest(args.ocr_manifest)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    pipeline = DocumentPipeline()
    if args.seed_samples:
        sample_root = Path("samples")
        for sample in (sample_root / "arabic_harakat.txt", sample_root / "english_rag.txt"):
            pipeline.ingest(sample.name, sample.read_bytes())
    result = run_benchmark(pipeline)
    result["retrieval_comparison"] = compare_retrieval_strategies(pipeline)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["aggregate"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
