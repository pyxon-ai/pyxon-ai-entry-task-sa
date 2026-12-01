from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import statistics
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, replace

from .analysis import ContentAnalyzer
from .arabic import normalize_for_search, truncate_graphemes
from .chunking import IntelligentChunker
from .document_analysis import PROMPT_VERSION
from .embeddings import MultilingualEmbedder
from .intents import GLOBAL_INTENTS, QueryIntent, QueryIntentRouter
from .llm_client import ProviderError
from .models import (
    AnswerStatus,
    Chunk,
    GeneratedAnswer,
    IngestionResult,
    ParsedDocument,
    RetrievalResult,
    TextBlock,
)
from .parsers import DocumentParser
from .provenance import validate_provenance
from .question_analysis import analyze_question
from .retrieval import HybridRetriever
from .semantic import SemanticAnalyzer
from .storage import SQLStore, VectorStore
from .summarization import LocalExtractiveSummarizer

LOGGER = logging.getLogger("pyxon.pipeline")
# Chunks before the located event that a causal question's context also receives.
CAUSAL_CONTEXT_SPAN = int(os.getenv("CAUSAL_CONTEXT_SPAN", "3"))

INGESTION_STAGES = (
    "extraction",
    "text_validation",
    "structure",
    "chunking",
    "sql_storage",
    "vector_indexing",
    "semantic_analysis",
    "final_validation",
)


def processing_timings(stage_statuses: dict, elapsed_ms: float) -> dict:
    """Wall-clock breakdown of one ingestion, from monotonic stage timings.

    ``elapsed_ms`` is the ``ingest()`` call. The semantic stage either ran inside it or,
    when deferred, ran afterwards as its own step (marked ``"run": "separate"``). The
    result separates the time until the document was searchable from the semantic time,
    so the UI never presents the indexing time as the whole processing time.
    """
    semantic = stage_statuses.get("semantic_analysis", {})
    semantic_ms = float(semantic.get("ms") or 0.0)
    separate = semantic.get("run") == "separate"
    ready_ms = elapsed_ms if separate else max(0.0, elapsed_ms - semantic_ms)
    status = semantic.get("status", "pending")
    if status == "deferred":
        state = "semantic_pending"
    elif status == "skipped":
        state = "indexed_ready"
    elif status == "failed":
        state = "semantic_failed"
    elif semantic.get("cache") == "hit":
        state = "semantic_cached"
    elif status == "partial":
        state = "semantic_partial"
    else:
        state = "semantic_complete"
    return {
        "ready_for_retrieval_ms": round(ready_ms, 1),
        "semantic_ms": round(semantic_ms, 1),
        "total_ms": round(ready_ms + semantic_ms, 1),
        "semantic_cache": semantic.get("cache")
        or ("hit" if state == "semantic_cached" else "miss"),
        "vectors_reused": bool(
            stage_statuses.get("vector_indexing", {}).get("reused_existing_vectors")
        ),
        "stage_ms": {
            stage: stage_statuses[stage]["ms"]
            for stage in INGESTION_STAGES
            if stage_statuses.get(stage, {}).get("ms") is not None
        },
        "state": state,
    }


def semantic_summary_from_dict(payload: dict):
    """Rebuild a ``SemanticSummary`` from its stored JSON form."""
    from .models import ConceptInsight, SemanticSummary

    def insights(values) -> tuple:
        return tuple(
            ConceptInsight(
                str(item.get("name", "")),
                str(item.get("explanation", "")),
                tuple(item.get("source_pages") or ()),
                tuple(item.get("evidence") or ()),
                str(item.get("category", "concept")),
            )
            for item in values or ()
            if isinstance(item, dict)
        )

    return SemanticSummary(
        title=str(payload.get("title") or ""),
        author=payload.get("author"),
        concepts=insights(payload.get("concepts")),
        core_idea=str(payload.get("core_idea") or ""),
        model=str(payload.get("model") or "local-fallback"),
        document_type=str(payload.get("document_type") or "general_article"),
        language=str(payload.get("language") or "unknown"),
        summary=str(payload.get("summary") or ""),
        entities=insights(payload.get("entities")),
        topics=insights(payload.get("topics")),
        suggested_questions=tuple(payload.get("suggested_questions") or ()),
        section_summaries=tuple(payload.get("section_summaries") or ()),
        central_idea_evidence=tuple(payload.get("central_idea_evidence") or ()),
        summary_evidence=tuple(payload.get("summary_evidence") or ()),
        status=str(payload.get("status") or "local"),
        diagnostics=dict(payload.get("diagnostics") or {}),
    )


class IngestionError(RuntimeError):
    """A required ingestion stage failed; ``stages`` holds every stage status."""

    def __init__(self, stage: str, stages: dict, error: Exception) -> None:
        self.stage = stage
        self.stages = stages
        super().__init__(f"{stage} failed: {type(error).__name__}")


class DocumentPipeline:
    PIPELINE_VERSION = (
        "parser-5-glyph-layout|extraction-2-adaptive|arabic-4|structure-1|chunker-7-spans"
        "|semantic-3|classifier-3|intent-2|retrieval-2"
    )

    def __init__(
        self,
        *,
        parser=None,
        analyzer=None,
        chunker=None,
        embedder=None,
        sql=None,
        vectors=None,
        semantic_analyzer=None,
    ) -> None:
        """Build the default pipeline or inject adapters for tests/custom deployments."""
        self.parser = parser or DocumentParser()
        self.analyzer = analyzer or ContentAnalyzer()
        self.semantic_analyzer = semantic_analyzer or SemanticAnalyzer()
        self.chunker = chunker or IntelligentChunker.from_environment()
        self.embedder = embedder or MultilingualEmbedder()
        self.sql = sql or SQLStore()
        self.vectors = vectors or VectorStore(self.embedder.dimension)
        self.retriever = HybridRetriever(self.sql, self.vectors, self.embedder)
        self.intent_router = QueryIntentRouter(
            self.embedder if hasattr(self.embedder, "documents") else None
        )
        self.summarizer = LocalExtractiveSummarizer()
        self._source_block_cache: dict[str, dict[int, str]] = {}

    def ingest(
        self,
        name: str,
        content: bytes,
        progress_callback: Callable[[str], None] | None = None,
        force_ocr_pages: tuple[int, ...] = (),
        extraction_mode: str | None = None,
        parser: DocumentParser | None = None,
        run_semantic: bool = True,
    ) -> IngestionResult:
        """Parse, chunk, store and index a document; optionally analyse it.

        With ``run_semantic=False`` the optional model stage is not started: a cached
        analysis for the same content and configuration is still attached (no request),
        otherwise the stage is reported as ``deferred`` and can be run later with
        :meth:`document_analysis` without re-parsing or re-indexing."""

        def progress(stage: str) -> None:
            if progress_callback:
                progress_callback(stage)

        started = time.perf_counter()
        stages: dict[str, dict] = {name: {"status": "pending"} for name in INGESTION_STAGES}

        def run(stage: str, action):
            stage_started = time.perf_counter()
            try:
                value = action()
            except Exception as error:
                LOGGER.exception("Ingestion stage %s failed for %s", stage, name)
                stages[stage] = {
                    "status": "failed",
                    "error_type": type(error).__name__,
                    "ms": round((time.perf_counter() - stage_started) * 1000, 1),
                }
                raise IngestionError(stage, stages, error) from error
            stages[stage] = {
                "status": "ok",
                "ms": round((time.perf_counter() - stage_started) * 1000, 1),
            }
            return value

        progress("reading")
        document = run(
            "extraction",
            lambda: (parser or self.parser).parse(
                name, content, force_ocr_pages=force_ocr_pages, extraction_mode=extraction_mode
            ),
        )
        progress("processing")
        unresolved = tuple(document.metadata.get("unresolved_pages", ()))
        stages["text_validation"] = {
            "status": "warning" if unresolved or not document.text.strip() else "ok",
            "unresolved_pages": list(unresolved),
        }
        analysis = run("structure", lambda: self.analyzer.analyze(document))
        document_id = str(uuid.uuid5(uuid.NAMESPACE_URL, document.sha256))
        progress("structure")
        chunks = run("chunking", lambda: self.chunker.chunk(document_id, document, analysis))
        stages["chunking"]["chunks"] = len(chunks)
        progress("chunking")
        # The stored summary starts as the local one; a document-level analysis is
        # added afterwards and can be retried without re-parsing or re-indexing.
        analysis = replace(
            analysis,
            semantic_summary=SemanticAnalyzer(model="").analyze(
                document, analysis.key_concepts, chunks
            ),
        )
        document.metadata["named_entities"] = analysis.named_entities
        provenance = self._validate_provenance(document, chunks, content)
        document.metadata["provenance_validation"] = provenance
        embedding_model = getattr(self.embedder, "model_name", type(self.embedder).__name__)
        document.metadata["embedding_model"] = embedding_model
        # Snapshot of the stored version (same content hash => same id), taken before
        # the SQL rows are replaced, so unchanged chunks can keep their vectors.
        previous_record = self.sql.document_record(document_id) or {}
        previous_chunks = (
            {str(row["id"]): str(row["text"]) for row in self.sql.document_chunks(document_id)}
            if previous_record
            else {}
        )
        previous_model = (previous_record.get("document_metadata") or {}).get("embedding_model")
        progress("storage")
        run(
            "sql_storage",
            lambda: self.sql.save(
                document_id,
                document,
                analysis,
                chunks,
                source_content=content,
                pipeline_version=self.PIPELINE_VERSION,
            ),
        )
        progress("embedding")

        reused_vectors = False

        def unchanged_vectors() -> bool:
            """True when re-embedding would reproduce exactly the stored vectors."""
            if (
                not previous_chunks
                or previous_model != embedding_model
                or previous_chunks != {chunk.id: chunk.text for chunk in chunks}
                or not hasattr(self.vectors, "point_ids")
            ):
                return False
            try:
                return self.vectors.point_ids(document_id) == set(previous_chunks)
            except Exception:  # noqa: BLE001 - any doubt means re-index
                return False

        def index() -> None:
            nonlocal reused_vectors
            if unchanged_vectors():
                reused_vectors = True
                return
            vectors = self.embedder.documents([chunk.text for chunk in chunks])
            if hasattr(self.vectors, "delete_document"):
                self.vectors.delete_document(document_id)
            self.vectors.upsert(chunks, vectors)

        run("vector_indexing", index)
        stages["vector_indexing"]["reused_existing_vectors"] = reused_vectors
        semantic_summary = analysis.semantic_summary
        cached_payload = (
            None
            if run_semantic or not self.semantic_analyzer.model
            else self.cached_document_analysis(document_id)
        )
        if cached_payload:
            self.sql.expose_semantic_summary(
                document_id,
                {k: v for k, v in cached_payload.items() if k not in {"cached_at", "cache"}},
            )
            semantic_summary = semantic_summary_from_dict(cached_payload)
            stages["semantic_analysis"] = {
                "status": cached_payload.get("status", "complete"),
                "cache": "hit",
                "ms": 0.0,
            }
        elif self.semantic_analyzer.model and not run_semantic:
            stages["semantic_analysis"] = {"status": "deferred"}
        elif self.semantic_analyzer.model:
            progress("semantic")
            semantic_started = time.perf_counter()
            # Optional stage: the document is already stored and indexed, so no failure
            # here may discard it. Unexpected errors are logged and classified "unknown".
            try:
                payload = self.document_analysis(document_id)
            except Exception as error:  # noqa: BLE001 - classified and reported below
                if not isinstance(error, ProviderError):
                    LOGGER.exception("Semantic analysis failed for %s", name)
                    error = ProviderError("unknown", type(error).__name__)
                stages["semantic_analysis"] = {
                    "status": "failed",
                    "error": error.as_dict(),
                    "ms": round((time.perf_counter() - semantic_started) * 1000, 1),
                }
            else:
                semantic_summary = semantic_summary_from_dict(payload)
                stages["semantic_analysis"] = {
                    "status": payload.get("status", "complete"),
                    "cache": payload.get("cache"),
                    "ms": round((time.perf_counter() - semantic_started) * 1000, 1),
                }
        else:
            stages["semantic_analysis"] = {"status": "skipped", "reason": "no_model_configured"}
        progress("validation")
        stored_chunks = self.sql.chunk_count(document_id)
        indexed = None
        if hasattr(self.vectors, "point_ids"):
            try:
                indexed = len(self.vectors.point_ids(document_id))
            except Exception:  # noqa: BLE001 - reported as unverifiable below
                LOGGER.exception("Could not count vectors for %s", document_id)
        consistent = stored_chunks == len(chunks) and indexed in (None, len(chunks))
        stages["final_validation"] = {
            "status": "ok" if consistent else "failed",
            "sql_chunks": stored_chunks,
            "vector_points": indexed,
            "expected_chunks": len(chunks),
        }
        analysis = replace(analysis, semantic_summary=semantic_summary)
        progress("complete")
        indexed_pages = tuple(
            sorted({block.page for block in document.blocks if block.page is not None})
        )
        chunk_pages = tuple(
            sorted(
                {
                    int(page)
                    for chunk in chunks
                    for page in chunk.metadata.get("source_pages", ())
                    if page is not None
                }
            )
        )
        return IngestionResult(
            document_id=document_id,
            document_name=document.name,
            strategy=analysis.strategy,
            strategy_reasons=analysis.reasons,
            chunks_created=len(chunks),
            elapsed_ms=(time.perf_counter() - started) * 1000,
            concepts=analysis.key_concepts,
            named_entities=analysis.named_entities,
            semantic_summary=analysis.semantic_summary,
            page_count=int(
                document.metadata.get("total_pdf_pages")
                or len({block.page for block in document.blocks if block.page is not None})
            ),
            word_count=len(document.text.split()),
            language=analysis.language,
            document_type=(
                analysis.semantic_summary.document_type
                if analysis.semantic_summary
                else "general_article"
            ),
            indexed=True,
            pages_with_extracted_text=len(document.metadata.get("pages_with_extracted_text", ())),
            empty_pages=tuple(document.metadata.get("empty_pages", ())),
            failed_pages=tuple(document.metadata.get("failed_pages", ())),
            ocr_processed_pages=tuple(document.metadata.get("ocr_processed_pages", ())),
            indexed_pages=indexed_pages,
            extraction_warnings=tuple(document.metadata.get("warnings", ())),
            pipeline_version=self.PIPELINE_VERSION,
            stage_statuses=stages,
            processing_diagnostics={
                **document.metadata.get("diagnostics", {}),
                "normalized_pages": tuple(document.metadata.get("normalized_pages", ())),
                "reconstruction_pages": tuple(document.metadata.get("reconstruction_pages", ())),
                "ocr_candidate_pages": tuple(document.metadata.get("ocr_candidate_pages", ())),
                "blank_pages": tuple(document.metadata.get("blank_pages", ())),
                "unresolved_pages": tuple(document.metadata.get("unresolved_pages", ())),
                "ocr_provider": document.metadata.get("ocr_provider"),
                "ocr_dpi": document.metadata.get("ocr_dpi"),
                "chunk_covered_pages": chunk_pages,
                "chunk_coverage_missing_pages": tuple(
                    sorted(set(indexed_pages) - set(chunk_pages))
                ),
                "parsing_duration_ms": document.metadata.get("parsing_duration_ms", 0.0),
                "extraction_mode": document.metadata.get("extraction_mode"),
                "provenance_validation": provenance,
            },
            chunk_statistics=self._chunk_statistics(chunks),
        )

    @staticmethod
    def _validate_provenance(document, chunks, content: bytes) -> dict:
        from .structure import MARGINAL_KINDS

        page_texts: dict[int, list[str]] = {}
        page_blocks: dict[int, list[dict]] = {}
        content_pages: set[int] = set()
        for block in document.blocks:
            if block.page is None:
                continue
            page_texts.setdefault(block.page, []).append(block.text)
            if block.kind not in MARGINAL_KINDS:
                content_pages.add(block.page)
                page_blocks.setdefault(block.page, []).append(
                    {
                        "text": block.text,
                        "bbox": block.metadata.get("bbox"),
                        "kind": block.kind,
                        "engine": block.metadata.get("extraction_engine"),
                    }
                )
        is_pdf = document.media_type == "application/pdf"
        return validate_provenance(
            chunks,
            {page: "\n".join(texts) for page, texts in page_texts.items()},
            content_pages,
            pdf_content=content if is_pdf else None,
            page_blocks=page_blocks if is_pdf else None,
        )

    @staticmethod
    def _chunk_statistics(chunks) -> dict[str, float]:
        if not chunks:
            return {}
        lengths = [len(chunk.text) for chunk in chunks]
        token_lengths = [len(chunk.normalized_text.split()) for chunk in chunks]
        unique = len({chunk.normalized_text for chunk in chunks})
        pages = {
            int(page)
            for chunk in chunks
            for page in (
                chunk.metadata.get("source_pages")
                or tuple(
                    range(
                        chunk.page_start,
                        (chunk.page_end or chunk.page_start) + 1,
                    )
                )
                if chunk.page_start is not None
                else ()
            )
            if page is not None
        }
        return {
            "minimum_chars": float(min(lengths)),
            "maximum_chars": float(max(lengths)),
            "average_chars": statistics.mean(lengths),
            "median_chars": statistics.median(lengths),
            "minimum_tokens": float(min(token_lengths)),
            "maximum_tokens": float(max(token_lengths)),
            "average_tokens": statistics.mean(token_lengths),
            "duplicate_ratio": 1.0 - unique / len(chunks),
            "page_coverage": float(len(pages)),
        }

    def search(
        self,
        query: str,
        limit: int = 5,
        document_id: str | None = None,
        strategy: str = "hybrid",
        rerank: bool = False,
    ) -> list[RetrievalResult]:
        return self.retriever.search(
            query,
            limit=limit,
            document_id=document_id,
            strategy=strategy,
            rerank=rerank,
        )

    def documents(self) -> list[dict[str, str]]:
        return self.sql.list_documents()

    def answer(self, query: str, results: list[RetrievalResult]) -> GeneratedAnswer:
        return self.semantic_analyzer.answer(query, results)

    def respond(
        self,
        query: str,
        *,
        document_id: str,
        limit: int = 5,
        strategy: str = "hybrid",
        rerank: bool = True,
    ) -> tuple[GeneratedAnswer, list[RetrievalResult], QueryIntent]:
        """Route a question to document-wide or retrieval-based processing."""
        intent = self.intent_router.route(query)
        routing = dict(getattr(self.intent_router, "last_decision", {}) or {})
        record = self.sql.document_record(document_id)
        if record is None:
            return (
                GeneratedAnswer(
                    "لم أجد المستند المحدد.",
                    (),
                    "system",
                    False,
                    status=AnswerStatus.PROCESSING_ERROR,
                    intent=intent.value,
                ),
                [],
                intent,
            )
        if intent == QueryIntent.DOCUMENT_METADATA:
            return self._metadata_answer(record, query), [], intent

        if intent in GLOBAL_INTENTS:
            return self._document_wide_answer(query, intent, document_id, record)
        # A generated causal answer needs the chain of events, so it gets wider retrieval
        # and the passages before the event. The local extractive answerer picks a single
        # sentence, where extra candidates only add noise (measured: rabbit_revenge).
        causal_context = intent == QueryIntent.CAUSAL_QA and bool(self.semantic_analyzer.model)
        retrieval_limit = (
            max(limit, 8)
            if causal_context
            or intent
            in {
                QueryIntent.COMPARISON,
                QueryIntent.MULTI_HOP_QA,
                QueryIntent.RELATIONSHIP_QA,
                QueryIntent.ENTITY_DESCRIPTION,
                QueryIntent.CHARACTER_ROLE,
            }
            else limit
        )
        retrieval_started = time.perf_counter()
        results = self.search(
            query,
            limit=retrieval_limit,
            document_id=document_id,
            strategy=strategy,
            rerank=rerank,
        )
        if causal_context:
            results = self._with_preceding_context(query, results, document_id, strategy)
        retrieval_ms = (time.perf_counter() - retrieval_started) * 1000
        if (
            intent in {QueryIntent.COMPARISON, QueryIntent.MULTI_HOP_QA}
            and not self.semantic_analyzer.model
        ):
            answer = self._local_synthesis_evidence(query, results, intent)
            traced = replace(
                answer,
                diagnostics=self._retrieval_trace(
                    query, intent, strategy, rerank, results, retrieval_ms, 0.0
                ),
            )
            return (
                self._validate_answer_citations(traced, results),
                results,
                intent,
            )
        generation_started = time.perf_counter()
        answer = self.semantic_analyzer.answer(query, results)
        generation_ms = (time.perf_counter() - generation_started) * 1000
        traced = replace(
            answer,
            intent=intent.value,
            diagnostics={
                **answer.diagnostics,
                **self._retrieval_trace(
                    query, intent, strategy, rerank, results, retrieval_ms, generation_ms
                ),
                "intent_routing": routing,
            },
        )
        return (
            self._validate_answer_citations(traced, results),
            results,
            intent,
        )

    # ------------------------------------------------------ document-wide analysis
    def semantic_cache_key(self, record: dict) -> str:
        """Analysis cache key: document content + extraction pipeline + model +
        endpoint + prompt version + analysis configuration."""
        analyzer = self.semantic_analyzer
        material = json.dumps(
            [
                record.get("sha256"),
                record.get("pipeline_version", ""),
                analyzer.model,
                analyzer.base_url,
                PROMPT_VERSION,
                os.getenv("SEMANTIC_SECTION_CHARS", "16000"),
                analyzer.max_context_chars,
                "ar",  # output language of the analysis prompts
                # Evidence cites chunk ids, so a re-chunked document (other strategy or
                # chunk size) must not reuse an analysis built on the old chunks.
                self._chunk_fingerprint(str(record.get("id") or "")),
            ]
        )
        return hashlib.sha256(material.encode("utf-8")).hexdigest()[:32]

    def _chunk_fingerprint(self, document_id: str) -> str:
        digest = hashlib.sha256()
        for row in self.sql.document_chunks(document_id):
            digest.update(f"{row['id']}{row['text']}".encode())
        return digest.hexdigest()[:16]

    def cached_document_analysis(self, document_id: str) -> dict | None:
        record = self.sql.document_record(document_id)
        if record is None or not self.semantic_analyzer.model:
            return None
        cached = self.sql.load_semantic_analysis(document_id, self.semantic_cache_key(record))
        return {**cached, "cache": "hit"} if cached else None

    def document_analysis(self, document_id: str, *, force: bool = False) -> dict:
        """Hierarchical document analysis, cached in SQL by ``semantic_cache_key``.

        Raises ``ProviderError`` (classified, with an Arabic message) on failure.
        Re-running never re-parses or re-indexes the document."""
        record = self.sql.document_record(document_id)
        if record is None:
            raise ProviderError("database_error", "document not found")
        if not self.semantic_analyzer.model:
            raise ProviderError("not_configured")
        key = self.semantic_cache_key(record)
        if not force:
            cached = self.sql.load_semantic_analysis(document_id, key)
            if cached:
                payload = {k: v for k, v in cached.items() if k != "cached_at"}
                self.sql.expose_semantic_summary(document_id, payload)
                return {**cached, "cache": "hit"}
        chunks = self._stored_chunks(document_id)
        parsed = ParsedDocument(
            str(record.get("name") or document_id),
            str(record.get("media_type") or "text/plain"),
            [TextBlock(chunk.text, page=chunk.page_start) for chunk in chunks],
            str(record.get("sha256") or document_id),
        )
        summary = self.semantic_analyzer.analyze_document(parsed, chunks)
        payload = asdict(summary)
        payload["diagnostics"] = {**payload.get("diagnostics", {}), "cache_key": key}
        try:
            self.sql.save_semantic_analysis(
                document_id, key, summary.model, summary.status, payload
            )
        except sqlite3.Error as error:
            raise ProviderError("database_error", type(error).__name__) from error
        return {**payload, "cache": "miss"}

    def _stored_chunks(self, document_id: str) -> list[Chunk]:
        return [
            Chunk(
                str(row["id"]),
                document_id,
                int(row["position"]),
                str(row["text"]),
                str(row["normalized_text"]),
                page_start=row["page_start"],
                page_end=row["page_end"],
                section=row["section"],
                metadata=json.loads(row["metadata"] or "{}"),
            )
            for row in self.sql.document_chunks(document_id)
        ]

    def _document_wide_answer(
        self, query: str, intent: QueryIntent, document_id: str, record: dict
    ) -> tuple[GeneratedAnswer, list[RetrievalResult], QueryIntent]:
        """Summary / central idea / concepts from the whole document, never top-K."""
        routing = dict(getattr(self.intent_router, "last_decision", {}) or {})
        document_sources = self._document_sources(document_id)
        if not self.semantic_analyzer.model:
            if intent == QueryIntent.DOCUMENT_SUMMARY:
                answer = self.summarizer.summarize(document_sources)
                answer = replace(
                    answer, diagnostics={**answer.diagnostics, "intent_routing": routing}
                )
                return (
                    self._validate_answer_citations(answer, document_sources),
                    document_sources,
                    intent,
                )
            return (
                GeneratedAnswer(
                    "يتطلب هذا السؤال تفعيل نموذج لغوي (الوضع التوليدي)؛ الوضع المحلي لا "
                    "يستنتج الفكرة المحورية أو المفاهيم.",
                    (),
                    "local-capability",
                    False,
                    status=AnswerStatus.CAPABILITY_UNAVAILABLE,
                    intent=intent.value,
                    generation_model_status="not_configured",
                    diagnostics={"intent_routing": routing},
                ),
                [],
                intent,
            )
        try:
            analysis = self.document_analysis(document_id)
        except ProviderError as error:
            LOGGER.warning("Document analysis unavailable for %s: %s", document_id, error)
            return (
                GeneratedAnswer(
                    f"تعذّر إكمال التحليل الدلالي للمستند: {error.message_ar}",
                    (),
                    self.semantic_analyzer.model,
                    False,
                    status=AnswerStatus.MODEL_UNAVAILABLE,
                    intent=intent.value,
                    generation_model_status="unavailable",
                    analysis_mode="document_wide_analysis",
                    diagnostics={"model_error": error.as_dict(), "intent_routing": routing},
                ),
                [],
                intent,
            )
        by_id = {source.chunk_id: source for source in document_sources}
        evidence: list[dict] = []
        if intent == QueryIntent.CENTRAL_IDEA:
            text = str(analysis.get("core_idea") or "")
            evidence = list(analysis.get("central_idea_evidence") or [])
        elif intent == QueryIntent.DOCUMENT_SUMMARY:
            text = str(analysis.get("summary") or "")
            evidence = list(analysis.get("summary_evidence") or [])
        else:
            concepts = analysis.get("concepts") or []
            text = "\n".join(
                f"• {item.get('name')}: {item.get('explanation')}" for item in concepts
            )
            for item in concepts:
                quote = next(iter(item.get("evidence") or []), "")
                normalized = normalize_for_search(quote)
                match = next(
                    (
                        source
                        for source in document_sources
                        if normalized and normalized in normalize_for_search(source.text)
                    ),
                    None,
                )
                if match is not None:
                    evidence.append({"chunk_id": match.chunk_id, "quote": quote})
        results: list[RetrievalResult] = []
        for item in evidence:
            source = by_id.get(str(item.get("chunk_id")))
            if source is not None and source not in results:
                results.append(source)
        status = (
            AnswerStatus.NOT_FOUND_IN_DOCUMENT
            if not text
            else AnswerStatus.PARTIAL_ANSWER
            if analysis.get("status") != "complete" or not results
            else AnswerStatus.ANSWER_FOUND
        )
        diagnostics = analysis.get("diagnostics") or {}
        answer = GeneratedAnswer(
            text or "لم يُستخرج هذا العنصر من التحليل الدلالي للمستند.",
            tuple(range(1, len(results) + 1)),
            str(analysis.get("model") or self.semantic_analyzer.model),
            bool(text),
            partial=status == AnswerStatus.PARTIAL_ANSWER,
            status=status,
            intent=intent.value,
            generation_model_status="available",
            analysis_mode="document_wide_analysis",
            diagnostics={
                "intent_routing": routing,
                "document_analysis": {
                    "cache": analysis.get("cache"),
                    "status": analysis.get("status"),
                    "coverage": diagnostics.get("coverage"),
                    "summary_support": diagnostics.get("summary_support"),
                    "central_idea_support": diagnostics.get("central_idea_support"),
                    "prompt_version": diagnostics.get("prompt_version"),
                },
            },
        )
        return self._validate_answer_citations(answer, results), results, intent

    def delete_document(self, document_id: str) -> bool:
        """Remove a document from both stores: vectors first, then SQL.

        If the vector delete fails, nothing is removed from SQL, so the document stays
        consistent and the delete can be retried.
        """
        self.vectors.delete_document(document_id)
        self._source_block_cache.pop(document_id, None)
        return self.sql.delete_document(document_id)

    def source_block_texts(self, document_id: str) -> dict[int, str]:
        """Parsed block texts (by block order) of a stored page-less document (TXT/DOCX/DOC).

        Such documents have no ``document_pages`` rows, so chunk spans point into parsed
        blocks. The original bytes cannot be compared directly (a DOCX is a ZIP archive and
        a TXT may be cp1256/UTF-16), so the stored original is parsed again, deterministically.
        """
        cache = self._source_block_cache
        if document_id in cache:
            return cache[document_id]
        record = self.sql.document_record(document_id) or {}
        content = self.sql.source_content(document_id)
        blocks: dict[int, str] = {}
        if content and record.get("name"):
            try:
                parsed = self.parser.parse(record["name"], content)
            except Exception:  # noqa: BLE001 - an unparseable source simply fails validation
                LOGGER.warning("source re-parse failed for citation validation", exc_info=True)
            else:
                blocks = {block.order: block.text for block in parsed.blocks}
        if len(cache) > 32:
            cache.clear()
        cache[document_id] = blocks
        return blocks

    def verify_block_spans(self, document_id: str, spans, chunk_text: str) -> tuple[bool, int]:
        """Check page-less chunk spans against the re-parsed source blocks."""
        blocks = self.source_block_texts(document_id)
        normalized_chunk = normalize_for_search(chunk_text)
        checked = 0
        for span in spans:
            if span.get("page") is not None:
                continue
            source = blocks.get(int(span.get("block_order", -1)))
            start, end = int(span.get("start", -1)), int(span.get("end", -1))
            if source is None or start < 0 or end <= start or end > len(source):
                return False, 0
            if normalize_for_search(source[start:end]) not in normalized_chunk:
                return False, 0
            checked += 1
        return checked > 0, checked

    def _validate_answer_citations(
        self, answer: GeneratedAnswer, results: list[RetrievalResult]
    ) -> GeneratedAnswer:
        """Keep only citations that resolve to persisted source text and spans."""
        valid: list[int] = []
        rejected: list[dict] = []
        for citation in answer.citations:
            if not 1 <= citation <= len(results):
                rejected.append({"citation": citation, "reason": "out_of_range"})
                continue
            result = results[citation - 1]
            spans = result.metadata.get("source_spans") or ()
            pages = {row["page_number"]: row for row in self.sql.document_pages(result.document_id)}
            checked = 0
            span_valid = True
            for span in spans:
                page_number = span.get("page")
                if page_number is None:
                    continue
                page = pages.get(int(page_number))
                field = str(span.get("field") or "display_text")
                source = str(page.get(field) or "") if page else ""
                start, end = int(span.get("start", -1)), int(span.get("end", -1))
                if page is None or start < 0 or end <= start or end > len(source):
                    span_valid = False
                    break
                if normalize_for_search(source[start:end]) not in normalize_for_search(result.text):
                    span_valid = False
                    break
                checked += 1
            if spans and not pages:
                span_valid, checked = self.verify_block_spans(
                    result.document_id, spans, result.text
                )
            if span_valid and checked:
                valid.append(citation)
            else:
                rejected.append({"citation": citation, "reason": "source_span_mismatch"})
        diagnostics = {
            **answer.diagnostics,
            "citation_validation": {
                "valid": not rejected and (bool(valid) or not answer.citations),
                "accepted": valid,
                "rejected": rejected,
            },
        }
        if answer.answerable and answer.citations and not valid:
            return replace(
                answer,
                text="تعذّر التحقق من استشهادات الإجابة مقابل النص الأصلي.",
                citations=(),
                answerable=False,
                status=AnswerStatus.INSUFFICIENT_RETRIEVAL_CONFIDENCE,
                diagnostics=diagnostics,
            )
        return replace(
            answer,
            citations=tuple(dict.fromkeys(valid)),
            diagnostics=diagnostics,
        )

    def _with_preceding_context(
        self,
        query: str,
        results: list[RetrievalResult],
        document_id: str,
        strategy: str,
        span: int = CAUSAL_CONTEXT_SPAN,
    ) -> list[RetrievalResult]:
        """Causal context: the passages leading up to the event the question asks about.

        A cause is usually told before its effect, and those earlier passages rarely share
        the question's words. The event is located by searching the question's content
        words without its causal frame ("ما الأسباب التي أدت إلى …"); the ``span`` chunks
        before it are appended after the ranked results (ranked citations keep their
        numbers) and flagged ``context_expansion`` in their metadata.
        """
        event_query = " ".join(analyze_question(query).content_tokens)
        if not event_query or span <= 0:
            return results
        anchors = self.search(
            event_query, limit=1, document_id=document_id, strategy=strategy, rerank=True
        )
        if not anchors:
            return results
        present = {result.chunk_id for result in results}
        added = [
            RetrievalResult(
                chunk_id=row["id"],
                document_id=row["document_id"],
                text=row["text"],
                score=0.0,
                metadata={
                    **json.loads(row["metadata"]),
                    "page_start": row["page_start"],
                    "page_end": row["page_end"],
                    "section": row["section"],
                    "document_name": row["document_name"],
                    "context_expansion": (
                        "causal_anchor" if row["id"] == anchors[0].chunk_id else "preceding"
                    ),
                },
            )
            for row in self.sql.preceding_chunks(anchors[0].chunk_id, span)
            if row["id"] not in present
        ]
        return [*results, *added]

    def _local_synthesis_evidence(
        self, query: str, results: list[RetrievalResult], intent: QueryIntent
    ) -> GeneratedAnswer:
        generic = {
            "علاقة",
            "احداث",
            "القصة",
            "المستند",
            "بين",
            "دور",
            "ماذا",
            "كيف",
        }
        terms = {
            token
            for token in normalize_for_search(query).split()
            if len(token) >= 3 and token not in generic
        }
        supported = [
            (index, result)
            for index, result in enumerate(results, 1)
            if not terms or any(term in normalize_for_search(result.text) for term in terms)
        ]
        if not supported:
            return GeneratedAnswer(
                "لم تكن تغطية الاسترجاع كافية لبناء إجابة موثقة.",
                (),
                "local-evidence",
                False,
                status=AnswerStatus.INSUFFICIENT_RETRIEVAL_CONFIDENCE,
                intent=intent.value,
            )
        selected = supported[:4]
        excerpts = []
        for _, result in selected:
            excerpt = result.text.strip().replace("\n", " ")
            excerpts.append(f"• {truncate_graphemes(excerpt, 260)}")
        return GeneratedAnswer(
            "عُثر على أدلة ذات صلة، لكن الوضع المحلي لا يقدّم تركيبًا دلاليًا موثوقًا "
            "لهذا النوع من الأسئلة. الأدلة المسترجعة:\n" + "\n".join(excerpts),
            tuple(index for index, _ in selected),
            "local-evidence",
            False,
            status=AnswerStatus.EVIDENCE_FOUND_SYNTHESIS_REQUIRED,
            intent=intent.value,
        )

    def _retrieval_trace(
        self,
        query: str,
        intent: QueryIntent,
        strategy: str,
        rerank: bool,
        results: list[RetrievalResult],
        retrieval_ms: float,
        generation_ms: float,
    ) -> dict:
        return {
            "raw_query": query,
            "normalized_query": normalize_for_search(query),
            "intent": intent.value,
            "strategy": strategy,
            "rerank_enabled": rerank,
            "retrieval_latency_ms": retrieval_ms,
            "generation_latency_ms": generation_ms,
            "embedding_model": getattr(self.embedder, "model_name", type(self.embedder).__name__),
            **getattr(self.retriever, "last_trace", {}),
            "generation_model": self.semantic_analyzer.model or "local-extractive",
            "results": [
                {
                    "chunk_id": result.chunk_id,
                    "page_start": result.metadata.get("page_start"),
                    "page_end": result.metadata.get("page_end"),
                    "dense_rank": result.dense_rank,
                    "sparse_rank": result.sparse_rank,
                    "dense_score": result.metadata.get("dense_score"),
                    "sparse_score": result.metadata.get("sparse_score"),
                    "fusion_score": result.metadata.get("fusion_score", result.score),
                    "rerank_score": result.metadata.get("rerank_score"),
                }
                for result in results
            ],
        }

    def _document_sources(self, document_id: str) -> list[RetrievalResult]:
        rows = self.sql.document_chunks(document_id)
        return [
            RetrievalResult(
                chunk_id=row["id"],
                document_id=row["document_id"],
                text=row["text"],
                score=1.0,
                metadata={
                    **json.loads(row["metadata"]),
                    "page_start": row["page_start"],
                    "page_end": row["page_end"],
                    "section": row["section"],
                    "document_name": row["document_name"],
                },
            )
            for row in rows
        ]

    @staticmethod
    def _metadata_answer(record: dict, query: str) -> GeneratedAnswer:
        metadata = record.get("document_metadata") or {}
        semantic = record.get("semantic_summary") or {}
        normalized = query.casefold()
        if "صف" in normalized or "page" in normalized:
            value = metadata.get("total_pdf_pages")
            text = (
                f"عدد صفحات المستند الفيزيائية هو {value}."
                if value
                else "لا يتوفر عدد صفحات ثابت لهذا المستند."
            )
        elif "نوع" in normalized or "type" in normalized:
            labels = {
                "literary_story": "قصة أدبية",
                "legal_document": "وثيقة قانونية",
                "academic_research": "بحث أكاديمي",
                "technical_documentation": "توثيق تقني",
                "general_article": "مقال عام",
            }
            kind = semantic.get("document_type", "unknown_mixed")
            text = f"نوع المستند: {labels.get(kind, 'غير محدد أو مختلط')}."
        elif "لغة" in normalized or "language" in normalized:
            text = f"لغة المستند المسجلة: {record.get('language', 'غير محددة')}."
        else:
            text = f"اسم المستند: {record['name']}."
        return GeneratedAnswer(
            text,
            (),
            "verified-metadata",
            True,
            status=AnswerStatus.ANSWER_FOUND,
            intent=QueryIntent.DOCUMENT_METADATA.value,
        )
