from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any


class ChunkStrategy(StrEnum):
    FIXED = "fixed"
    DYNAMIC = "dynamic"


class AnswerStatus(StrEnum):
    ANSWER_FOUND = "answer_found"
    PARTIAL_ANSWER = "partial_answer"
    NOT_FOUND_IN_DOCUMENT = "not_found_in_document"
    CAPABILITY_UNAVAILABLE = "capability_unavailable"
    PROCESSING_ERROR = "processing_error"
    MODEL_UNAVAILABLE = "model_unavailable"
    EVIDENCE_FOUND_SYNTHESIS_REQUIRED = "evidence_found_synthesis_required"
    INSUFFICIENT_RETRIEVAL_CONFIDENCE = "insufficient_retrieval_confidence"


@dataclass(frozen=True)
class ConceptInsight:
    name: str
    explanation: str
    source_pages: tuple[int, ...] = ()
    evidence: tuple[str, ...] = ()
    category: str = "concept"


@dataclass(frozen=True)
class SemanticSummary:
    title: str
    author: str | None
    concepts: tuple[ConceptInsight, ...]
    core_idea: str
    model: str
    document_type: str = "general_article"
    language: str = "unknown"
    summary: str = ""
    entities: tuple[ConceptInsight, ...] = ()
    topics: tuple[ConceptInsight, ...] = ()
    suggested_questions: tuple[str, ...] = ()
    section_summaries: tuple[dict[str, Any], ...] = ()
    central_idea_evidence: tuple[dict[str, Any], ...] = ()
    summary_evidence: tuple[dict[str, Any], ...] = ()
    # complete | partial | failed | local
    status: str = "local"
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GeneratedAnswer:
    text: str
    citations: tuple[int, ...]
    model: str
    answerable: bool = True
    partial: bool = False
    status: AnswerStatus = AnswerStatus.ANSWER_FOUND
    intent: str = "factual_qa"
    diagnostics: dict[str, Any] = field(default_factory=dict)
    generation_model_status: str = "not_configured"
    analysis_mode: str = "local_extractive"
    retrieval_status: str = "evidence_found"


@dataclass(frozen=True)
class TextBlock:
    text: str
    page: int | None = None
    order: int = 0
    kind: str = "paragraph"
    raw_text: str | None = None
    retrieval_text: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedDocument:
    name: str
    media_type: str
    blocks: list[TextBlock]
    sha256: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n\n".join(block.text for block in self.blocks if block.text.strip())

    @property
    def raw_text(self) -> str:
        return "\n\n".join(
            (block.raw_text if block.raw_text is not None else block.text)
            for block in self.blocks
            if (block.raw_text if block.raw_text is not None else block.text).strip()
        )


@dataclass(frozen=True)
class DocumentAnalysis:
    strategy: ChunkStrategy
    language: str
    reasons: tuple[str, ...]
    paragraph_count: int
    heading_count: int
    length_variation: float
    key_concepts: tuple[str, ...]
    semantic_summary: SemanticSummary | None = None
    named_entities: tuple[str, ...] = ()


@dataclass
class Chunk:
    id: str
    document_id: str
    position: int
    text: str
    normalized_text: str
    page_start: int | None = None
    page_end: int | None = None
    section: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievalResult:
    chunk_id: str
    document_id: str
    text: str
    score: float
    dense_rank: int | None = None
    sparse_rank: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class IngestionResult:
    document_id: str
    document_name: str
    strategy: ChunkStrategy
    strategy_reasons: tuple[str, ...]
    chunks_created: int
    elapsed_ms: float
    concepts: tuple[str, ...]
    semantic_summary: SemanticSummary | None = None
    named_entities: tuple[str, ...] = ()
    storage_path: Path | None = None
    page_count: int = 0
    word_count: int = 0
    language: str = "unknown"
    document_type: str = "general_article"
    indexed: bool = True
    pages_with_extracted_text: int = 0
    empty_pages: tuple[int, ...] = ()
    failed_pages: tuple[int, ...] = ()
    ocr_processed_pages: tuple[int, ...] = ()
    indexed_pages: tuple[int, ...] = ()
    extraction_warnings: tuple[str, ...] = ()
    pipeline_version: str = ""
    processing_diagnostics: dict[str, Any] = field(default_factory=dict)
    chunk_statistics: dict[str, float] = field(default_factory=dict)
    stage_statuses: dict[str, Any] = field(default_factory=dict)
