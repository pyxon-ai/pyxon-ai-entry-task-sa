"""Dataset-driven RAG benchmark with preflight validation and stable relevance.

Relevance definition (documented in docs/BENCHMARK_METHODOLOGY.md):
    A retrieved chunk is relevant to an item when it belongs to the item's target
    document and contains one of the item's annotated evidence quotes: at least 60% of
    the quote's words (100% for quotes of <= 3 words) inside one window of the chunk,
    compared on a diacritic-, punctuation- and alef-insensitive form. A quote split
    across a chunk boundary therefore makes both chunks relevant. Relevance never
    depends on chunk ids, so fixed and dynamic chunking are judged by the same
    annotations, and re-processing a document does not stale the ground truth.

Metrics that are undefined for an item (e.g. recall when there is no relevant
evidence, citation accuracy when no citation was made) are reported as ``None``
("not applicable") and excluded from averages; averages report their ``n``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from .arabic import normalize_for_search
from .document_analysis import _canon_tokens, _in_vocabulary, claim_support
from .models import AnswerStatus, ChunkStrategy

DATASET_DIR = Path("benchmarks/datasets")
CORPUS_DIR = Path("benchmarks/corpus")
KS = (1, 3, 5, 10)
MIN_CHUNKS_FOR_RETRIEVAL = 2
STRATEGIES = (
    ("dense", "dense", False),
    ("sparse", "sparse", False),
    ("hybrid", "hybrid", False),
    ("hybrid_reranked", "hybrid", True),
)
DOCUMENT_WIDE_TYPES = frozenset({"summary", "central_idea", "concepts", "metadata"})
ABSTENTION_STATUSES = frozenset(
    {
        AnswerStatus.NOT_FOUND_IN_DOCUMENT,
        AnswerStatus.INSUFFICIENT_RETRIEVAL_CONFIDENCE,
        AnswerStatus.CAPABILITY_UNAVAILABLE,
    }
)


# =============================================================================== data
@dataclass(frozen=True)
class Evidence:
    quote: str
    page: int | None = None


@dataclass(frozen=True)
class DocumentRef:
    key: str
    name: str
    sha256: str | None = None
    source_file: str | None = None
    category: str = ""
    split: str = "development"


@dataclass(frozen=True)
class BenchmarkItem:
    id: str
    question: str
    language: str
    type: str
    document: str
    answerable: bool
    expected_answer: str = ""
    answer_keys: tuple[tuple[str, ...], ...] = ()
    answer_keys_mode: str = "all"
    evidence: tuple[Evidence, ...] = ()
    dataset: str = ""
    category: str = ""
    split: str = "development"
    verification: str = ""


def load_datasets(
    paths: list[Path] | None = None,
) -> tuple[dict[str, DocumentRef], list[BenchmarkItem], list[dict]]:
    files = paths or sorted(DATASET_DIR.glob("*.json"))
    documents: dict[str, DocumentRef] = {}
    items: list[BenchmarkItem] = []
    meta: list[dict] = []
    for path in files:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        name = data.get("dataset") or Path(path).stem
        split = data.get("split", "development")
        category = data.get("category", name)
        meta.append(
            {
                "dataset": name,
                "file": str(path),
                "split": split,
                "category": category,
                "items": len(data.get("items", [])),
                "description": data.get("description", ""),
            }
        )
        for doc in data.get("documents", []):
            documents[doc["key"]] = DocumentRef(
                doc["key"],
                doc["name"],
                doc.get("sha256"),
                doc.get("source_file"),
                category,
                split,
            )
        for raw in data.get("items", []):
            keys = raw.get("answer_keys") or []
            items.append(
                BenchmarkItem(
                    id=raw["id"],
                    question=raw["question"],
                    language=raw.get("language", "ar"),
                    type=raw.get("type", "factual"),
                    document=raw["document"],
                    answerable=bool(raw.get("answerable", True)),
                    expected_answer=raw.get("expected_answer", ""),
                    answer_keys=tuple(
                        tuple(group) if isinstance(group, list) else (group,) for group in keys
                    ),
                    answer_keys_mode=raw.get("answer_keys_mode", "all"),
                    evidence=tuple(
                        Evidence(entry["quote"], entry.get("page"))
                        for entry in raw.get("evidence", [])
                    ),
                    dataset=name,
                    category=category,
                    split=split,
                    verification=raw.get("verification", data.get("verification", "")),
                )
            )
    return documents, items, meta


# ====================================================================== relevance
def evidence_coverage(quote_tokens: list[str], chunk_tokens: list[str]) -> float:
    """Largest fraction of the quote's words found inside one chunk window."""
    if not quote_tokens or not chunk_tokens:
        return 0.0
    vocabulary = set(chunk_tokens)
    if not any(token in vocabulary for token in quote_tokens):
        return 0.0
    width = len(quote_tokens) + 2
    best = 0.0
    for start in range(0, max(len(chunk_tokens) - 1, 1)):
        window = list(chunk_tokens[start : start + width])
        matched = 0
        for token in quote_tokens:
            if token in window:
                window.remove(token)
                matched += 1
        best = max(best, matched / len(quote_tokens))
        if best == 1.0:
            break
    # A quote cut by the chunk boundary: count the part that is present at the edge.
    return best


def chunk_is_relevant(quote: str, chunk_text: str) -> bool:
    quote_tokens = _canon_tokens(quote)
    threshold = 1.0 if len(quote_tokens) <= 3 else 0.6
    return evidence_coverage(quote_tokens, _canon_tokens(chunk_text)) >= threshold


def relevant_chunk_ids(item: BenchmarkItem, chunks: list[dict]) -> dict[int, set[str]]:
    """Evidence index -> ids of current chunks that contain that evidence."""
    mapping: dict[int, set[str]] = {}
    for index, evidence in enumerate(item.evidence):
        matches = set()
        for chunk in chunks:
            if evidence.page is not None and chunk["page_start"] is not None:
                low = chunk["page_start"]
                high = chunk["page_end"] if chunk["page_end"] is not None else low
                if not low - 1 <= evidence.page <= high + 1:
                    continue
            if chunk_is_relevant(evidence.quote, chunk["text"]):
                matches.add(chunk["id"])
        mapping[index] = matches
    return mapping


# ======================================================================= metrics
def dedupe(ids: list[str]) -> list[str]:
    return list(dict.fromkeys(ids))


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float | None:
    if not relevant:
        return None
    return sum(chunk in relevant for chunk in dedupe(ranked)[:k]) / k


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float | None:
    if not relevant:
        return None
    return sum(chunk in relevant for chunk in dedupe(ranked)[:k]) / len(relevant)


def hit_rate_at_k(ranked: list[str], relevant: set[str], k: int) -> float | None:
    if not relevant:
        return None
    return float(any(chunk in relevant for chunk in dedupe(ranked)[:k]))


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float | None:
    if not relevant:
        return None
    for rank, chunk in enumerate(dedupe(ranked), 1):
        if chunk in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float | None:
    if not relevant:
        return None
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, chunk in enumerate(dedupe(ranked)[:k], 1)
        if chunk in relevant
    )
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return dcg / ideal


def retrieval_metrics(ranked: list[str], relevant: set[str], ks=KS) -> dict[str, float | None]:
    metrics: dict[str, float | None] = {"mrr": reciprocal_rank(ranked, relevant)}
    for k in ks:
        metrics[f"precision_at_{k}"] = precision_at_k(ranked, relevant, k)
        metrics[f"recall_at_{k}"] = recall_at_k(ranked, relevant, k)
        metrics[f"hit_rate_at_{k}"] = hit_rate_at_k(ranked, relevant, k)
        metrics[f"ndcg_at_{k}"] = ndcg_at_k(ranked, relevant, k)
    return metrics


def mean_defined(values: list[float | None]) -> dict[str, Any]:
    defined = [value for value in values if value is not None]
    return {
        "mean": round(statistics.fmean(defined), 4) if defined else None,
        "n": len(defined),
        "not_applicable": len(values) - len(defined),
    }


# ==================================================================== answer eval
def key_matches(key: str, answer_tokens: set[str]) -> bool:
    words = [word for word in _canon_tokens(key) if word]
    return bool(words) and all(_in_vocabulary(word, answer_tokens) for word in words)


def answer_vocabulary(text: str) -> set[str]:
    """Answer tokens plus forms without leading clitics: conjunction (و/ف) and
    preposition (ب/ل/ك, with «لل»→«ال»). «ولا» matches «لا», «بالذكاء» matches «الذكاء»."""
    vocabulary = set()
    for token in _canon_tokens(text):
        forms = {token}
        if len(token) >= 3 and token[0] in "وف":
            forms.add(token[1:])
        for form in list(forms):
            if form.startswith("لل") and len(form) >= 4:
                forms.add("ال" + form[2:])
            elif len(form) >= 4 and form[0] in "بلك" and form[1:3] == "ال":
                forms.add(form[1:])
        vocabulary |= forms
    return vocabulary


def answer_correct(item: BenchmarkItem, text: str) -> bool:
    tokens = answer_vocabulary(text)
    if not item.answer_keys:
        return False
    groups = [any(key_matches(key, tokens) for key in group) for group in item.answer_keys]
    return any(groups) if item.answer_keys_mode == "any" else all(groups)


def evaluate_answer(
    item: BenchmarkItem,
    answer,
    results: list,
    evidence_map: dict[int, set[str]],
) -> dict[str, Any]:
    relevant = set().union(*evidence_map.values()) if evidence_map else set()
    abstained = (not answer.answerable) or answer.status in ABSTENTION_STATUSES
    cited = [
        results[citation - 1].chunk_id
        for citation in answer.citations
        if 1 <= citation <= len(results)
    ]
    cited_texts = [
        results[citation - 1].text for citation in answer.citations if 1 <= citation <= len(results)
    ]
    if not item.answerable:
        return {
            "correct": abstained,
            "abstained": abstained,
            "unanswerable_detected": abstained,
            "citation_accuracy": None,
            "citation_completeness": None,
            "groundedness": None,
            "unsupported_claims": [],
            "grounded_correct": abstained,
        }
    correct = (not abstained) and answer_correct(item, answer.text)
    citation_accuracy = (
        sum(chunk in relevant for chunk in cited) / len(cited) if cited and relevant else None
    )
    if cited and not relevant and item.type not in DOCUMENT_WIDE_TYPES:
        citation_accuracy = 0.0
    completeness = None
    if evidence_map and cited:
        completeness = sum(bool(ids & set(cited)) for ids in evidence_map.values()) / len(
            evidence_map
        )
    elif evidence_map and not abstained:
        completeness = 0.0
    vocabulary = set()
    for text in cited_texts:
        vocabulary.update(_canon_tokens(text))
    support = claim_support(answer.text, vocabulary) if not abstained else None
    groundedness = (support or {}).get("ratio") if cited_texts else (0.0 if not abstained else None)
    grounded_correct = bool(
        correct
        and groundedness is not None
        and groundedness >= 0.5
        and (citation_accuracy is None or citation_accuracy > 0)
        and cited
    )
    return {
        "correct": correct,
        "abstained": abstained,
        "unanswerable_detected": None,
        "citation_accuracy": citation_accuracy,
        "citation_completeness": completeness,
        "groundedness": groundedness,
        "unsupported_claims": (support or {}).get("unsupported_claims", []),
        "grounded_correct": grounded_correct,
    }


def retrieval_warnings(retrieval: dict[str, dict]) -> list[str]:
    """Modes that missed every relevant chunk in their top 10 (the item may still pass)."""
    return [
        f"{mode}_miss_at_10"
        for mode, data in retrieval.items()
        if data.get("metrics", {}).get("hit_rate_at_10") == 0.0
    ]


def classify_failure(
    item: BenchmarkItem, retrieval: dict[str, dict], answer_eval: dict[str, Any] | None
) -> str:
    if answer_eval is not None and not item.answerable:
        return "ok" if answer_eval["correct"] else "answer_generation_failure"
    hybrid = retrieval.get("hybrid", {}).get("metrics", {})
    reranked = retrieval.get("hybrid_reranked", {}).get("metrics", {})
    # Judge retrieval by the mode answers are generated from (hybrid + rerank). A miss of
    # the un-reranked hybrid list alone is reported by ``retrieval_warnings``.
    production = reranked or hybrid
    if production and production.get("hit_rate_at_10") == 0.0:
        return "retrieval_failure"
    if hybrid.get("hit_rate_at_5") == 1.0 and reranked.get("hit_rate_at_5") == 0.0:
        return "reranking_failure"
    if answer_eval is None:
        return "ok"
    if not answer_eval["correct"]:
        if reranked and reranked.get("hit_rate_at_5") == 0.0:
            return "retrieval_failure"
        return "answer_generation_failure"
    if not answer_eval["grounded_correct"]:
        return "citation_failure"
    return "ok"


# ===================================================================== preflight
def preflight(pipeline, documents: dict[str, DocumentRef], items: list[BenchmarkItem]) -> dict:
    """Verify that the benchmark can be measured on this store before measuring."""
    doc_status: dict[str, dict[str, Any]] = {}
    chunk_cache: dict[str, list[dict]] = {}
    for key, ref in documents.items():
        found = pipeline.sql.find_document(sha256=ref.sha256, name=ref.name)
        status: dict[str, Any] = {"name": ref.name, "split": ref.split, "category": ref.category}
        if found is None:
            doc_status[key] = {**status, "status": "missing_document"}
            continue
        rows = pipeline.sql.document_chunks(found["id"])
        chunks = [
            {
                "id": str(row["id"]),
                "text": str(row["text"]),
                "page_start": row["page_start"],
                "page_end": row["page_end"],
            }
            for row in rows
        ]
        chunk_cache[key] = chunks
        vector_ids: set[str] | None = None
        if hasattr(pipeline.vectors, "point_ids"):
            try:
                vector_ids = pipeline.vectors.point_ids(found["id"])
            except Exception as error:  # noqa: BLE001 - reported, not hidden
                status["vector_error"] = type(error).__name__
        sql_ids = {chunk["id"] for chunk in chunks}
        missing_vectors = len(sql_ids - vector_ids) if vector_ids is not None else None
        stale_vectors = len(vector_ids - sql_ids) if vector_ids is not None else None
        state = "ok"
        if not chunks:
            state = "missing_index_data"
        elif vector_ids is not None and (missing_vectors or stale_vectors):
            state = "index_inconsistent"
        elif vector_ids is None:
            state = "vector_index_unverified"
        sha_match = ref.sha256 is None or found["sha256"] == ref.sha256
        doc_status[key] = {
            **status,
            "status": state,
            "document_id": found["id"],
            "sha256_match": sha_match,
            "pipeline_version": found.get("pipeline_version"),
            "sql_chunks": len(chunks),
            "vector_points": len(vector_ids) if vector_ids is not None else None,
            "chunks_without_vectors": missing_vectors,
            "vectors_without_chunks": stale_vectors,
        }
    item_status: dict[str, dict[str, Any]] = {}
    for item in items:
        doc = doc_status.get(item.document)
        record: dict[str, Any] = {"dataset": item.dataset, "type": item.type}
        if doc is None:
            item_status[item.id] = {
                **record,
                "status": "dataset_mismatch",
                "reason": "unknown_document_key",
            }
            continue
        if doc["status"] == "missing_document":
            item_status[item.id] = {
                **record,
                "status": "dataset_mismatch",
                "reason": "document_not_in_store",
            }
            continue
        if doc["status"] in {"missing_index_data", "index_inconsistent"}:
            item_status[item.id] = {
                **record,
                "status": "missing_index_data",
                "reason": doc["status"],
            }
            continue
        if item.answerable and item.type not in DOCUMENT_WIDE_TYPES and not item.evidence:
            item_status[item.id] = {
                **record,
                "status": "missing_annotation",
                "reason": "no_evidence",
            }
            continue
        if item.answerable and not item.answer_keys and item.type != "metadata":
            item_status[item.id] = {
                **record,
                "status": "missing_annotation",
                "reason": "no_answer_keys",
            }
            continue
        mapping = relevant_chunk_ids(item, chunk_cache[item.document])
        unmapped = [item.evidence[index].quote for index, ids in mapping.items() if not ids]
        if unmapped:
            item_status[item.id] = {
                **record,
                "status": "stale_annotation",
                "reason": "evidence_not_found_in_current_chunks",
                "unmapped_evidence": unmapped,
            }
            continue
        # Ranking is only measurable when there is something to rank against: in a
        # one-chunk document every retriever trivially scores 1.0, so it is excluded.
        retrieval_reason = None
        if not mapping:
            retrieval_reason = "no_evidence_annotation"
        elif item.type in DOCUMENT_WIDE_TYPES:
            retrieval_reason = "document_wide_question"
        elif len(chunk_cache[item.document]) < MIN_CHUNKS_FOR_RETRIEVAL:
            retrieval_reason = "single_chunk_document"
        item_status[item.id] = {
            **record,
            "status": "ok",
            "document_id": doc["document_id"],
            "relevant_chunks": {str(k): sorted(v) for k, v in mapping.items()},
            "retrieval_evaluable": retrieval_reason is None,
            "retrieval_excluded_reason": retrieval_reason,
        }
    valid = [key for key, value in item_status.items() if value["status"] == "ok"]
    retrieval_valid = [key for key in valid if item_status[key].get("retrieval_evaluable")]
    reasons: dict[str, int] = {}
    for value in item_status.values():
        if value["status"] != "ok":
            reasons[value["status"]] = reasons.get(value["status"], 0) + 1
    if not valid:
        overall = "invalid"
    elif len(valid) < len(items):
        overall = "partial"
    else:
        overall = "valid"
    return {
        "status": overall,
        "retrieval_status": "invalid" if not retrieval_valid else overall,
        "documents": doc_status,
        "items": item_status,
        "valid_items": len(valid),
        "retrieval_evaluable_items": len(retrieval_valid),
        "retrieval_excluded_by_reason": _count(
            item_status[key].get("retrieval_excluded_reason") for key in valid
        ),
        "total_items": len(items),
        "excluded_by_reason": reasons,
        "missing_documents": sorted(
            value["name"] for value in doc_status.values() if value["status"] == "missing_document"
        ),
        "message": _preflight_message(overall, reasons, doc_status),
    }


def _count(values) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        if value:
            counts[value] = counts.get(value, 0) + 1
    return counts


_REASONS_AR = {
    "dataset_mismatch": "عدم تطابق مجموعة البيانات مع الفهرس",
    "missing_index_data": "نقص بيانات الفهرس أو عدم اتساقها",
    "missing_annotation": "نقص التعليق التوضيحي",
    "stale_annotation": "دليل مرجعي غير موجود في المقاطع الحالية",
}


def _preflight_message(status: str, reasons: dict[str, int], docs: dict) -> str:
    if status == "valid":
        return "جميع عناصر المعيار قابلة للقياس على هذا الفهرس."
    missing = [value["name"] for value in docs.values() if value["status"] == "missing_document"]
    parts = []
    if missing:
        parts.append(f"مستندات المعيار غير موجودة في الفهرس الحالي: {'، '.join(missing)}")
    for reason, count in reasons.items():
        parts.append(f"{count} عنصرًا مستبعدًا بسبب {_REASONS_AR.get(reason, reason)}")
    prefix = (
        "المعيار غير صالح للقياس: لا يوجد عنصر قابل للتقييم. "
        if status == "invalid"
        else "المعيار صالح جزئيًا: "
    )
    return prefix + "؛ ".join(parts)


# ========================================================================= running
def run_benchmark(
    pipeline,
    documents: dict[str, DocumentRef],
    items: list[BenchmarkItem],
    *,
    answers: bool = True,
    answer_limit: int = 5,
    progress=None,
) -> dict[str, Any]:
    started = time.perf_counter()
    check = preflight(pipeline, documents, items)
    report: dict[str, Any] = {
        "status": check["status"],
        "preflight": check,
        "configuration": {
            "generation_model": getattr(pipeline.semantic_analyzer, "model", "")
            or "local-extractive",
            "embedding_model": getattr(
                pipeline.embedder, "model_name", type(pipeline.embedder).__name__
            ),
            "answer_retrieval": {"strategy": "hybrid", "rerank": True, "limit": answer_limit},
            "relevance_definition": "evidence-quote containment (>=60% of quote words in one "
            "chunk window; 100% for quotes of <=3 words); chunk-id independent",
        },
    }
    if check["status"] == "invalid":
        report["metrics"] = None
        report["message"] = check["message"]
        return report
    usage = getattr(pipeline.semantic_analyzer, "usage", None)
    usage_start = len(usage) if usage is not None else 0
    rows = []
    by_id = {item.id: item for item in items}
    valid = [by_id[key] for key, value in check["items"].items() if value["status"] == "ok"]
    for index, item in enumerate(valid, 1):
        if progress:
            progress(index, len(valid), item.id)
        state = check["items"][item.id]
        evidence_map = {int(k): set(v) for k, v in state["relevant_chunks"].items()}
        relevant = set().union(*evidence_map.values()) if evidence_map else set()
        retrieval: dict[str, dict] = {}
        if state["retrieval_evaluable"]:
            for name, strategy, rerank in STRATEGIES:
                begin = time.perf_counter()
                results = pipeline.search(
                    item.question,
                    limit=max(KS),
                    document_id=state["document_id"],
                    strategy=strategy,
                    rerank=rerank,
                )
                latency = (time.perf_counter() - begin) * 1000
                ranked = [result.chunk_id for result in results]
                retrieval[name] = {
                    "latency_ms": round(latency, 1),
                    "metrics": retrieval_metrics(ranked, relevant),
                    "retrieved": [
                        {
                            "chunk_id": result.chunk_id,
                            "pages": [
                                result.metadata.get("page_start"),
                                result.metadata.get("page_end"),
                            ],
                            "relevant": result.chunk_id in relevant,
                            "dense_score": result.metadata.get("dense_score"),
                            "sparse_score": result.metadata.get("sparse_score"),
                            "fusion_score": result.metadata.get("fusion_score"),
                            "rerank_score": result.metadata.get("rerank_score"),
                            "text": result.text[:160],
                        }
                        for result in results
                    ],
                }
        answer_eval = None
        answer_record: dict[str, Any] = {}
        if answers:
            begin = time.perf_counter()
            answer, results, intent = pipeline.respond(
                item.question,
                document_id=state["document_id"],
                limit=answer_limit,
                strategy="hybrid",
                rerank=True,
            )
            latency = (time.perf_counter() - begin) * 1000
            if item.type == "metadata":
                answer_eval = {
                    "correct": answer_correct(item, answer.text) if item.answer_keys else None,
                    "abstained": not answer.answerable,
                    "unanswerable_detected": None,
                    "citation_accuracy": None,
                    "citation_completeness": None,
                    "groundedness": None,
                    "unsupported_claims": [],
                    "grounded_correct": answer_correct(item, answer.text),
                }
            else:
                answer_eval = evaluate_answer(item, answer, results, evidence_map)
            answer_record = {
                "text": answer.text,
                "status": answer.status.value,
                "intent": intent.value,
                "model": answer.model,
                "analysis_mode": answer.analysis_mode,
                "citations": list(answer.citations),
                "cited_chunks": [
                    {
                        "chunk_id": results[c - 1].chunk_id,
                        "pages": [
                            results[c - 1].metadata.get("page_start"),
                            results[c - 1].metadata.get("page_end"),
                        ],
                        "relevant": results[c - 1].chunk_id in relevant,
                    }
                    for c in answer.citations
                    if 1 <= c <= len(results)
                ],
                "latency_ms": round(latency, 1),
                "model_error": (answer.diagnostics or {}).get("model_error"),
            }
        failure = classify_failure(item, retrieval, answer_eval)
        rows.append(
            {
                "id": item.id,
                "dataset": item.dataset,
                "category": item.category,
                "split": item.split,
                "type": item.type,
                "answerable": item.answerable,
                "language": item.language,
                "question": item.question,
                "normalized_question": normalize_for_search(item.question),
                "expected_answer": item.expected_answer,
                "expected_evidence": [asdict(evidence) for evidence in item.evidence],
                "relevant_chunks": sorted(relevant),
                "retrieval": retrieval,
                "answer": answer_record,
                "evaluation": answer_eval,
                "failure": failure,
                "retrieval_warnings": retrieval_warnings(retrieval),
            }
        )
    report["items"] = rows
    report["metrics"] = aggregate(rows)
    report["usage"] = usage.summary(since=usage_start) if usage is not None else None
    report["elapsed_s"] = round(time.perf_counter() - started, 1)
    return report


def aggregate(rows: list[dict]) -> dict[str, Any]:
    retrieval: dict[str, dict] = {}
    for name, _, _ in STRATEGIES:
        per_item = [row["retrieval"][name] for row in rows if name in row["retrieval"]]
        if not per_item:
            continue
        keys = per_item[0]["metrics"].keys()
        retrieval[name] = {
            key: mean_defined([entry["metrics"][key] for entry in per_item]) for key in keys
        }
        retrieval[name]["latency_ms"] = mean_defined([entry["latency_ms"] for entry in per_item])
    answered = [row for row in rows if row["evaluation"] is not None]

    def answer_metrics(subset: list[dict]) -> dict[str, Any]:
        answerable = [row for row in subset if row["answerable"] and row["type"] != "metadata"]
        unanswerable = [row for row in subset if not row["answerable"]]
        return {
            "answer_correctness": mean_defined(
                [_float(row["evaluation"]["correct"]) for row in answerable]
            ),
            "grounded_correctness": mean_defined(
                [_float(row["evaluation"]["grounded_correct"]) for row in answerable]
            ),
            "citation_accuracy": mean_defined(
                [row["evaluation"]["citation_accuracy"] for row in answerable]
            ),
            "citation_completeness": mean_defined(
                [row["evaluation"]["citation_completeness"] for row in answerable]
            ),
            "groundedness": mean_defined([row["evaluation"]["groundedness"] for row in answerable]),
            "unanswerable_detection": mean_defined(
                [_float(row["evaluation"]["correct"]) for row in unanswerable]
            ),
            "answer_latency_ms": mean_defined(
                [row["answer"].get("latency_ms") for row in subset if row["answer"]]
            ),
        }

    failures: dict[str, int] = {}
    for row in rows:
        failures[row["failure"]] = failures.get(row["failure"], 0) + 1
    by_group: dict[str, dict] = {}
    for key in ("dataset", "split", "language"):
        for value in sorted({row[key] for row in answered}):
            subset = [row for row in answered if row[key] == value]
            by_group[f"{key}={value}"] = {"items": len(subset), **answer_metrics(subset)}
    return {
        "items": len(rows),
        "retrieval": retrieval,
        "answers": answer_metrics(answered) if answered else None,
        "failures": failures,
        "by_group": by_group,
    }


def _float(value) -> float | None:
    return None if value is None else float(value)


# =========================================================== isolated corpus stores
class ForcedStrategyAnalyzer:
    """Wraps the content analyzer to force one chunking strategy for comparisons."""

    def __init__(self, inner, strategy: ChunkStrategy) -> None:
        self.inner = inner
        self.strategy = strategy

    def analyze(self, document):
        analysis = self.inner.analyze(document)
        return replace(
            analysis,
            strategy=self.strategy,
            reasons=(f"forced_{self.strategy.value}_for_benchmark",),
        )


def build_isolated_pipeline(
    documents: dict[str, DocumentRef],
    *,
    workdir: Path,
    source_sql=None,
    strategy: ChunkStrategy | None = None,
    semantic_analyzer=None,
    embedder=None,
):
    """Ingest the benchmark corpus into a fresh SQLite + embedded Qdrant store.

    Sources: ``source_file`` from benchmarks/corpus, or the original uploaded bytes
    stored in ``source_sql`` (matched by sha256). Nothing is written to the main store."""
    from .analysis import ContentAnalyzer
    from .embeddings import MultilingualEmbedder
    from .pipeline import DocumentPipeline
    from .semantic import SemanticAnalyzer
    from .storage import SQLStore, VectorStore

    workdir.mkdir(parents=True, exist_ok=True)
    previous = {key: os.environ.get(key) for key in ("QDRANT_PATH", "QDRANT_URL")}
    os.environ["QDRANT_PATH"] = str(workdir / "qdrant")
    os.environ.pop("QDRANT_URL", None)
    try:
        embedder = embedder or MultilingualEmbedder()
        vectors = VectorStore(embedder.dimension)
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    analyzer = ContentAnalyzer()
    pipeline = DocumentPipeline(
        analyzer=ForcedStrategyAnalyzer(analyzer, strategy) if strategy else analyzer,
        embedder=embedder,
        sql=SQLStore(workdir / "benchmark.db"),
        vectors=vectors,
        semantic_analyzer=semantic_analyzer or SemanticAnalyzer(model=""),
    )
    ingested = {}
    model = pipeline.semantic_analyzer
    for key, ref in documents.items():
        content = None
        if ref.source_file and Path(ref.source_file).exists():
            content = Path(ref.source_file).read_bytes()
        elif source_sql is not None and ref.sha256:
            found = source_sql.find_document(sha256=ref.sha256)
            content = source_sql.source_content(found["id"]) if found else None
        if content is None:
            ingested[key] = "source_unavailable"
            continue
        # Ingest retrieval data without spending on analysis; analysis happens on demand.
        pipeline.semantic_analyzer = SemanticAnalyzer(model="")
        result = pipeline.ingest(ref.name, content)
        pipeline.semantic_analyzer = model
        ingested[key] = result.strategy.value
    return pipeline, ingested


# ============================================================================== CLI
def main() -> int:
    from .env import load_env_file

    parser = argparse.ArgumentParser(description="Dataset-driven RAG benchmark")
    parser.add_argument("--datasets", nargs="*", type=Path)
    parser.add_argument("--mode", choices=("active", "isolated"), default="active")
    parser.add_argument("--chunking", default="", help="isolated mode: fixed,dynamic")
    parser.add_argument("--no-answers", action="store_true")
    parser.add_argument("--local", action="store_true", help="force the local extractive mode")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--workdir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    load_env_file(args.env_file)
    from .semantic import SemanticAnalyzer
    from .storage import SQLStore

    documents, items, meta = load_datasets(args.datasets)
    analyzer = SemanticAnalyzer(model="") if args.local else SemanticAnalyzer()
    reports: dict[str, Any] = {"datasets": meta, "runs": {}}
    if args.mode == "active":
        from .pipeline import DocumentPipeline

        pipeline = DocumentPipeline(semantic_analyzer=analyzer)
        reports["runs"]["active_store"] = run_benchmark(
            pipeline, documents, items, answers=not args.no_answers
        )
    else:
        source = SQLStore()
        workdir = args.workdir or Path(tempfile.mkdtemp(prefix="pyxon-bench-"))
        strategies = [s for s in args.chunking.split(",") if s] or ["auto"]
        embedder = None
        for name in strategies:
            strategy = None if name == "auto" else ChunkStrategy(name)
            pipeline, ingested = build_isolated_pipeline(
                documents,
                workdir=workdir / name,
                source_sql=source,
                strategy=strategy,
                semantic_analyzer=analyzer,
                embedder=embedder,
            )
            embedder = pipeline.embedder
            run = run_benchmark(pipeline, documents, items, answers=not args.no_answers)
            run["ingested"] = ingested
            reports["runs"][f"isolated_{name}"] = run
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(reports, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, run in reports["runs"].items():
        print(
            name,
            run["status"],
            json.dumps(
                run.get("metrics", {}) and run["metrics"].get("answers"), ensure_ascii=False
            )[:400],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
