from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .arabic import diacritic_diagnostics, normalize_for_search
from .models import AnswerStatus, GeneratedAnswer, RetrievalResult
from .semantic import _FUNCTION_STEMS, _stem, _stems, _term_matches

_DEFERRED = {
    AnswerStatus.EVIDENCE_FOUND_SYNTHESIS_REQUIRED,
    AnswerStatus.CAPABILITY_UNAVAILABLE,
}


@dataclass(frozen=True)
class RAGCase:
    id: str
    document_name: str
    query: str
    category: str
    language: str
    relevant_terms: tuple[str, ...]
    answer_terms: tuple[str, ...]
    answerable: bool
    answer_match: str = "any"
    # The question needs multi-passage synthesis (character description, central
    # idea). Local extractive mode is expected to defer explicitly, not to answer.
    requires_synthesis: bool = False
    # Phrases whose presence means the answer is about the wrong entity or is a
    # sentence that merely mentions the keyword (benchmark annotation only).
    forbidden_terms: tuple[str, ...] = ()


def load_cases(path: str | Path) -> tuple[RAGCase, ...]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    return tuple(
        RAGCase(
            **{
                **row,
                "relevant_terms": tuple(row.get("relevant_terms", ())),
                "answer_terms": tuple(row.get("answer_terms", ())),
                "forbidden_terms": tuple(row.get("forbidden_terms", ())),
            }
        )
        for row in rows
    )


def _matches(text: str, terms: tuple[str, ...], mode: str = "any") -> bool:
    normalized = normalize_for_search(text)
    text_stems = {_stem(token) for token in re.findall(r"[A-Za-z0-9_ء-ي]+", normalized)}
    hits = []
    for term in terms:
        normalized_term = normalize_for_search(term)
        phrase_hit = normalized_term in normalized
        term_stems = {_stem(token) for token in re.findall(r"[A-Za-z0-9_ء-ي]+", normalized_term)}
        hits.append(
            phrase_hit
            or bool(term_stems)
            and all(_term_matches(term_stem, text_stems) for term_stem in term_stems)
        )
    return bool(hits) and (all(hits) if mode == "all" else any(hits))


def _support(answer: str, cited_texts: list[str]) -> float:
    """Share of the answer's content stems found in its cited passages (lexical)."""
    cited = set().union(*(_stems(normalize_for_search(text)) for text in cited_texts))
    terms = {
        stem
        for stem in _stems(normalize_for_search(answer))
        if stem not in _FUNCTION_STEMS and len(stem) >= 3
    }
    if not terms:
        return 0.0
    return sum(_term_matches(term, cited) for term in terms) / len(terms)


def _arabic_text_clean(text: str) -> bool:
    signals = diacritic_diagnostics(text)
    return signals["presentation_forms"] == 0 and signals["detached_marks"] == 0


def _reciprocal_rank(flags: list[bool]) -> float:
    return next((1.0 / rank for rank, hit in enumerate(flags, 1) if hit), 0.0)


def _ndcg(flags: list[bool], k: int) -> float:
    dcg = sum(float(hit) / math.log2(rank + 1) for rank, hit in enumerate(flags[:k], 1))
    ideal_count = min(sum(flags), k)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    return dcg / ideal if ideal else 0.0


def _serialize_result(result: RetrievalResult, relevant: bool) -> dict[str, Any]:
    return {
        "chunk_id": result.chunk_id,
        "document_id": result.document_id,
        "relevant": relevant,
        "score": result.score,
        "dense_rank": result.dense_rank,
        "sparse_rank": result.sparse_rank,
        "page_start": result.metadata.get("page_start"),
        "page_end": result.metadata.get("page_end"),
        "dense_score": result.metadata.get("dense_score"),
        "sparse_score": result.metadata.get("sparse_score"),
        "fusion_score": result.metadata.get("fusion_score", result.score),
        "rerank_score": result.metadata.get("rerank_score"),
        "source_spans": result.metadata.get("source_spans", ()),
        "text": result.text,
    }


def validate_result_source(pipeline, result: RetrievalResult) -> dict[str, Any]:
    """Verify a retrieved chunk against its persisted page spans or original text bytes."""
    spans = result.metadata.get("source_spans") or ()
    pages = {row["page_number"]: row for row in pipeline.sql.document_pages(result.document_id)}
    errors: list[str] = []
    checked = 0
    for span in spans:
        page_number = span.get("page")
        if page_number is None:
            continue
        page = pages.get(int(page_number))
        if page is None:
            errors.append(f"missing_page:{page_number}")
            continue
        field = str(span.get("field") or "display_text")
        source = str(page.get(field) or "")
        start, end = int(span.get("start", -1)), int(span.get("end", -1))
        if start < 0 or end <= start or end > len(source):
            errors.append(f"invalid_span:{page_number}:{start}:{end}:{len(source)}")
            continue
        excerpt = source[start:end]
        if normalize_for_search(excerpt) not in normalize_for_search(result.text):
            errors.append(f"span_not_in_chunk:{page_number}:{start}:{end}")
            continue
        checked += 1
    if spans and not pages:
        valid, checked = pipeline.verify_block_spans(result.document_id, spans, result.text)
        if not valid:
            errors.append("chunk_not_in_original_text")
    if not spans:
        errors.append("missing_source_spans")
    return {"valid": bool(checked) and not errors, "checked_spans": checked, "errors": errors}


def validate_answer_citations(
    pipeline,
    answer: GeneratedAnswer,
    results: list[RetrievalResult],
) -> dict[str, Any]:
    checks = []
    for citation in answer.citations:
        if not 1 <= citation <= len(results):
            checks.append({"citation": citation, "valid": False, "errors": ["out_of_range"]})
            continue
        check = validate_result_source(pipeline, results[citation - 1])
        checks.append({"citation": citation, **check})
    valid = all(check["valid"] for check in checks) and (bool(checks) or not answer.answerable)
    return {"valid": valid, "checks": checks}


def _mean(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return statistics.fmean(values) if values else None


def _summary_quality(answer: GeneratedAnswer) -> dict[str, float]:
    bullets = [line.strip() for line in answer.text.splitlines() if line.strip().startswith("•")]
    boilerplate = re.compile(
        r"حقوق\s+(?:الطبع|النشر)|جميع\s+الحقوق|ردمك|isbn|دار\s+النشر|الناشر",
        re.I,
    )
    dialogue = re.compile(r"^(?:•\s*)?[\-–—]*\s*(?:قال|قلت|أجاب|سأل|هتف)\b")
    incomplete = [line for line in bullets if not re.search(r"[.!؟؛](?:\s*—\s*ص.*)?$", line)]
    arabic_chars = len(re.findall(r"[\u0600-\u06ff]", answer.text))
    letters = len(re.findall(r"[A-Za-z\u0600-\u06ff]", answer.text))
    return {
        "boilerplate_free": float(not boilerplate.search(answer.text)),
        "complete_sentence_ratio": 1.0 - len(incomplete) / max(len(bullets), 1),
        "disconnected_dialogue_free": float(not any(dialogue.search(line) for line in bullets)),
        "arabic_character_ratio": arabic_chars / max(letters, 1),
    }


def evaluate_rag(
    pipeline,
    cases: tuple[RAGCase, ...],
    *,
    k_values: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[str, Any]:
    documents = {row["name"]: row["id"] for row in pipeline.documents()}
    missing = sorted({case.document_name for case in cases} - set(documents))
    if missing:
        raise ValueError(f"Benchmark documents are not indexed: {missing}")

    retrieval: dict[str, Any] = {}
    retrieval_rows: dict[str, list[dict[str, Any]]] = {}
    for label, strategy, rerank in (
        ("dense", "dense", False),
        ("sparse", "sparse", False),
        ("hybrid", "hybrid", False),
        ("hybrid_reranked", "hybrid", True),
    ):
        rows = []
        for case in cases:
            if not case.answerable or not case.relevant_terms:
                continue
            started = time.perf_counter()
            results = pipeline.search(
                case.query,
                limit=max(k_values),
                document_id=documents[case.document_name],
                strategy=strategy,
                rerank=rerank,
            )
            latency_ms = (time.perf_counter() - started) * 1000
            flags = [_matches(item.text, case.relevant_terms) for item in results]
            rows.append(
                {
                    "id": case.id,
                    "query": case.query,
                    "category": case.category,
                    "language": case.language,
                    "latency_ms": latency_ms,
                    "mrr": _reciprocal_rank(flags),
                    "ndcg_at_10": _ndcg(flags, 10),
                    **{f"recall_at_{k}": float(any(flags[:k])) for k in k_values},
                    "trace": [
                        _serialize_result(item, hit)
                        for item, hit in zip(results, flags, strict=True)
                    ],
                }
            )
        retrieval_rows[label] = rows
        keys = ["latency_ms", "mrr", "ndcg_at_10", *(f"recall_at_{k}" for k in k_values)]
        retrieval[label] = {
            "aggregate": {key: _mean(rows, key) for key in keys},
            "cases": rows,
        }

    qa_rows = []
    for case in cases:
        started = time.perf_counter()
        answer, results, intent = pipeline.respond(
            case.query,
            document_id=documents[case.document_name],
            limit=5,
            strategy="hybrid",
            rerank=True,
        )
        total_ms = (time.perf_counter() - started) * 1000
        answered = answer.answerable and answer.status not in _DEFERRED
        deferred = answer.status in _DEFERRED
        # Wrong-attribution phrases are matched as contiguous phrases, not as bags of
        # stems: «عاد الأرنب» must not match an answer that says «عاد الذئب … الأرنب».
        normalized_answer = " ".join(normalize_for_search(answer.text).split())
        forbidden_hit = any(
            " ".join(normalize_for_search(term).split()) in normalized_answer
            for term in case.forbidden_terms
        )
        if case.answerable:
            correct = answered and _matches(answer.text, case.answer_terms, case.answer_match)
            unanswerable_correct = None
        else:
            correct = not answer.answerable or answer.status in {
                AnswerStatus.NOT_FOUND_IN_DOCUMENT,
                AnswerStatus.INSUFFICIENT_RETRIEVAL_CONFIDENCE,
            }
            unanswerable_correct = float(correct)
        citation = validate_answer_citations(pipeline, answer, results)
        cited = [results[i - 1].text for i in answer.citations if 1 <= i <= len(results)]
        support = _support(answer.text, cited) if answered and cited else None
        qa_rows.append(
            {
                **asdict(case),
                "intent": intent.value,
                "answer": answer.text,
                "answer_status": answer.status.value,
                "answered": float(answered),
                "answer_correct": float(correct),
                # Relevance is judged only on answers the system committed to:
                # correct content and no wrong-entity / mention-only phrase.
                "answer_relevance": (
                    float(correct and not forbidden_hit)
                    if answered and case.answerable
                    else 0.0
                    if answered
                    else None
                ),
                "entity_attribution": (
                    float(not forbidden_hit) if case.forbidden_terms and answered else None
                ),
                "groundedness": None if support is None else float(support >= 0.5),
                "support_ratio": support,
                "synthesis_deferred": (
                    float(deferred) if case.requires_synthesis and not correct else None
                ),
                "wrong_answer": float(answered and not correct),
                "arabic_text_clean": (
                    float(_arabic_text_clean(answer.text)) if case.language == "ar" else None
                ),
                "unanswerable_correct": unanswerable_correct,
                "citation_accuracy": float(citation["valid"]),
                "citation_validation": citation,
                "total_latency_ms": total_ms,
                "retrieval_latency_ms": answer.diagnostics.get("retrieval_latency_ms"),
                "generation_latency_ms": answer.diagnostics.get("generation_latency_ms"),
                "retrieval_trace": answer.diagnostics,
                "failed": (not correct and not (case.requires_synthesis and deferred))
                or not citation["valid"],
            }
        )

    summaries = []
    for name in sorted({case.document_name for case in cases}):
        query = (
            "لخّص أهم ما ورد في المستند."
            if name != "eval_unseen_en.txt"
            else "Summarize the document."
        )
        started = time.perf_counter()
        answer, sources, _ = pipeline.respond(query, document_id=documents[name])
        elapsed = (time.perf_counter() - started) * 1000
        citation = validate_answer_citations(pipeline, answer, sources)
        summaries.append(
            {
                "document_name": name,
                "answer": answer.text,
                "latency_ms": elapsed,
                "citation_accuracy": float(citation["valid"]),
                **_summary_quality(answer),
            }
        )

    qa_keys = [
        "answer_correct",
        "answered",
        "answer_relevance",
        "entity_attribution",
        "groundedness",
        "support_ratio",
        "wrong_answer",
        "synthesis_deferred",
        "arabic_text_clean",
        "citation_accuracy",
        "unanswerable_correct",
        "total_latency_ms",
        "retrieval_latency_ms",
        "generation_latency_ms",
    ]
    summary_keys = [
        "citation_accuracy",
        "boilerplate_free",
        "complete_sentence_ratio",
        "disconnected_dialogue_free",
        "arabic_character_ratio",
        "latency_ms",
    ]
    model = getattr(getattr(pipeline, "semantic_analyzer", None), "model", "") or ""
    return {
        "mode": "generative" if model else "local_extractive",
        "generation_model": model or "local-extractive",
        "embedding_model": getattr(
            pipeline.embedder, "model_name", type(pipeline.embedder).__name__
        ),
        "methodology": {
            "qrels": "human-authored benchmark-only term annotations; no production hardcoding",
            "answer_correctness": "required answer terms found after Arabic/search normalization",
            "citation_accuracy": (
                "every cited result resolves to persisted source spans or original text"
            ),
            "summarization_quality": "deterministic structural proxies; not a human semantic score",
            "answer_relevance": (
                "over answered cases: correct terms and no annotated wrong-entity phrase"
            ),
            "entity_attribution": "over answered cases that carry wrong-entity annotations",
            "groundedness": (
                "answer content stems found in its cited passages >= 50% (lexical proxy)"
            ),
            "synthesis_deferred": (
                "synthesis-only questions not answered correctly but explicitly deferred"
            ),
            "arabic_text_clean": "no presentation forms and no detached marks in the answer",
        },
        "retrieval": retrieval,
        "qa": {
            "aggregate": {key: _mean(qa_rows, key) for key in qa_keys},
            "by_category": {
                category: {
                    "answer_correct": _mean(
                        [row for row in qa_rows if row["category"] == category],
                        "answer_correct",
                    )
                }
                for category in sorted({row["category"] for row in qa_rows})
            },
            "cases": qa_rows,
            "failures": [row for row in qa_rows if row["failed"]],
        },
        "summarization": {
            "aggregate": {key: _mean(summaries, key) for key in summary_keys},
            "documents": summaries,
        },
    }


def main() -> int:
    from .pipeline import DocumentPipeline

    parser = argparse.ArgumentParser(description="Run document-scoped RAG evaluation")
    parser.add_argument("--cases", default="benchmarks/rag_cases.json")
    parser.add_argument("--output", default="benchmarks/rag_results.json")
    parser.add_argument("--env-file", default=".env", help="optional; values are never printed")
    args = parser.parse_args()
    from .env import load_env_file

    load_env_file(args.env_file)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = evaluate_rag(DocumentPipeline(), load_cases(args.cases))
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "retrieval": {k: v["aggregate"] for k, v in report["retrieval"].items()},
                "qa": report["qa"]["aggregate"],
                "summarization": report["summarization"]["aggregate"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
