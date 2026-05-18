import re
import time
from dataclasses import dataclass
from statistics import mean
from typing import Any, Dict, List, Optional

from .storage.storage_manager import StorageManager
from .chunking.chunker import Chunk


@dataclass
class RetrievalTestCase:
    question: str
    expected_chunk_ids: List[str]
    metadata_filters: Optional[Dict[str, Any]] = None


@dataclass
class ArabicSupportTestCase:
    query_with_harakat: str
    query_without_harakat: str
    expected_chunk_ids: Optional[List[str]] = None


class BenchmarkSuite:
    SENTENCE_ENDINGS = re.compile(r"[\.\!\?\u061F\u061B\u060C]$", re.UNICODE)

    def __init__(self, storage_manager: StorageManager):
        self.storage_manager = storage_manager

    def evaluate_retrieval_accuracy(
        self,
        test_cases: List[RetrievalTestCase],
        top_k: int = 5,
    ) -> Dict[str, Any]:
        hits = 0
        reciprocal_ranks = []
        results = []

        for case in test_cases:
            response = self.storage_manager.hybrid_search(
                query=case.question,
                metadata_filters=case.metadata_filters,
                top_k=top_k,
            )
            retrieved_ids = [item["chunk_id"] for item in response]
            rank = self._compute_rank(retrieved_ids, case.expected_chunk_ids)
            reciprocal_ranks.append(1.0 / rank if rank else 0.0)
            hits += 1 if rank else 0
            results.append({
                "question": case.question,
                "expected": case.expected_chunk_ids,
                "retrieved": retrieved_ids,
                "rank": rank,
            })

        return {
            "hit_rate": hits / len(test_cases) if test_cases else 0.0,
            "mrr": mean(reciprocal_ranks) if reciprocal_ranks else 0.0,
            "details": results,
        }

    @staticmethod
    def _compute_rank(retrieved_ids: List[str], expected_ids: List[str]) -> int:
        for position, chunk_id in enumerate(retrieved_ids, start=1):
            if chunk_id in expected_ids:
                return position
        return 0

    def evaluate_chunking_quality(self, chunks: List[Chunk]) -> Dict[str, Any]:
        mid_sentence_breaks = 0
        total_chunks = len(chunks)
        broken_chunks = []

        for chunk in chunks:
            text = chunk.text.strip()
            if not text:
                continue
            if not self.SENTENCE_ENDINGS.search(text):
                mid_sentence_breaks += 1
                broken_chunks.append({
                    "chunk_id": chunk.metadata.get("chunk_index"),
                    "text_preview": text[:120],
                })

        ratio = mid_sentence_breaks / total_chunks if total_chunks else 0.0
        return {
            "total_chunks": total_chunks,
            "mid_sentence_breaks": mid_sentence_breaks,
            "break_ratio": ratio,
            "broken_chunks": broken_chunks[:10],
        }

    def evaluate_arabic_support(
        self,
        test_cases: List[ArabicSupportTestCase],
        top_k: int = 5,
    ) -> Dict[str, Any]:
        results = []
        matched = 0

        for case in test_cases:
            response_with = self.storage_manager.hybrid_search(query=case.query_with_harakat, top_k=top_k)
            response_without = self.storage_manager.hybrid_search(query=case.query_without_harakat, top_k=top_k)
            ids_with = [item["chunk_id"] for item in response_with]
            ids_without = [item["chunk_id"] for item in response_without]
            is_equal = ids_with == ids_without or bool(set(ids_with) & set(ids_without))
            expected_match = self._compare_to_expected(ids_with, ids_without, case.expected_chunk_ids)
            if is_equal and expected_match:
                matched += 1

            results.append({
                "with_harakat": case.query_with_harakat,
                "without_harakat": case.query_without_harakat,
                "ids_with": ids_with,
                "ids_without": ids_without,
                "same_top_matches": is_equal,
                "expected_match": expected_match,
            })

        return {
            "tests": len(test_cases),
            "matched": matched,
            "match_rate": matched / len(test_cases) if test_cases else 0.0,
            "details": results,
        }

    @staticmethod
    def _compare_to_expected(ids_with: List[str], ids_without: List[str], expected_ids: Optional[List[str]]) -> bool:
        if not expected_ids:
            return True
        return bool(set(ids_with) & set(expected_ids)) or bool(set(ids_without) & set(expected_ids))

    def measure_performance(
        self,
        parse_and_store_fn,
        iterations: int = 1,
    ) -> Dict[str, Any]:
        times = []
        for _ in range(iterations):
            start = time.perf_counter()
            parse_and_store_fn()
            end = time.perf_counter()
            times.append(end - start)

        return {
            "iterations": iterations,
            "times": times,
            "average_time": mean(times) if times else 0.0,
            "min_time": min(times) if times else 0.0,
            "max_time": max(times) if times else 0.0,
        }

    def run_full_benchmark(
        self,
        retrieval_cases: List[RetrievalTestCase],
        arabic_cases: List[ArabicSupportTestCase],
        chunks: List[Chunk],
        parse_and_store_fn,
        top_k: int = 5,
        iterations: int = 1,
    ) -> Dict[str, Any]:
        return {
            "retrieval_accuracy": self.evaluate_retrieval_accuracy(retrieval_cases, top_k=top_k),
            "chunking_quality": self.evaluate_chunking_quality(chunks),
            "arabic_support": self.evaluate_arabic_support(arabic_cases, top_k=top_k),
            "performance": self.measure_performance(parse_and_store_fn, iterations=iterations),
        }


if __name__ == "__main__":
    print("BenchmarkSuite module loaded. Import and run with your StorageManager and test cases.")
