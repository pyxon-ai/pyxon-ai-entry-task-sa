import re
import statistics
from dataclasses import dataclass

import pyarabic.araby as araby

from app.config import get_settings


@dataclass
class Chunk:
    text: str
    index: int
    chunk_type: str
    token_count: int


@dataclass
class DocumentAnalysis:
    has_headers: bool
    has_tables: bool
    avg_paragraph_length: float
    structure_variance: float
    recommended_strategy: str


_HEADER_PATTERNS = re.compile(
    r"^(?:"
    r"#{1,6}\s"
    r"|(?:الفصل|الباب|القسم|المبحث|المطلب)\s"
    r"|\d+[\.\)]\s"
    r"|[أ-ي][\.\)]\s"
    r")",
    re.MULTILINE,
)

_TABLE_PATTERN = re.compile(r"\|.*\|.*\|", re.MULTILINE)


def _count_tokens(text: str) -> int:
    if not text:
        return 0
    words = araby.tokenize(text)
    return len(words)


def _split_sentences(text: str) -> list[str]:
    sentences = re.split(
        r"(?<=[.!?؟،\u06D4])\s+",
        text,
    )
    return [s.strip() for s in sentences if s.strip()]


def analyze_document(text: str) -> DocumentAnalysis:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    if not paragraphs:
        return DocumentAnalysis(
            has_headers=False,
            has_tables=False,
            avg_paragraph_length=0.0,
            structure_variance=0.0,
            recommended_strategy="fixed",
        )

    header_matches = _HEADER_PATTERNS.findall(text)
    has_headers = len(header_matches) >= 2

    table_matches = _TABLE_PATTERN.findall(text)
    has_tables = len(table_matches) >= 2

    para_lengths = [_count_tokens(p) for p in paragraphs]
    avg_length = statistics.mean(para_lengths) if para_lengths else 0.0

    if len(para_lengths) >= 2:
        stdev = statistics.stdev(para_lengths)
        variance = min(stdev / max(avg_length, 1.0), 1.0)
    else:
        variance = 0.0

    if has_headers or variance > 0.5:
        strategy = "semantic"
    else:
        strategy = "fixed"

    return DocumentAnalysis(
        has_headers=has_headers,
        has_tables=has_tables,
        avg_paragraph_length=avg_length,
        structure_variance=variance,
        recommended_strategy=strategy,
    )


def chunk_fixed(text: str, max_tokens: int = 512, overlap: int = 64) -> list[Chunk]:
    if not text.strip():
        return []

    words = araby.tokenize(text)
    if not words:
        return []

    chunks: list[Chunk] = []
    start = 0
    idx = 0

    while start < len(words):
        end = min(start + max_tokens, len(words))
        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words).strip()

        if chunk_text:
            chunks.append(
                Chunk(
                    text=chunk_text,
                    index=idx,
                    chunk_type="fixed",
                    token_count=len(chunk_words),
                )
            )
            idx += 1

        step = max_tokens - overlap
        if step <= 0:
            step = max_tokens
        start += step

    return chunks


def chunk_semantic(text: str, max_tokens: int = 512, overlap: int = 64) -> list[Chunk]:
    if not text.strip():
        return []

    sections = _split_by_headers(text)

    chunks: list[Chunk] = []
    idx = 0

    for section in sections:
        section_tokens = _count_tokens(section)

        if section_tokens <= max_tokens:
            if section.strip():
                chunks.append(
                    Chunk(
                        text=section.strip(),
                        index=idx,
                        chunk_type="semantic",
                        token_count=section_tokens,
                    )
                )
                idx += 1
        else:
            sub_chunks = _chunk_by_sentences(section, max_tokens, overlap)
            for sc in sub_chunks:
                sc.index = idx
                chunks.append(sc)
                idx += 1

    if not chunks:
        return chunk_fixed(text, max_tokens, overlap)

    return chunks


def _split_by_headers(text: str) -> list[str]:
    pattern = re.compile(
        r"\n(?=#{1,6}\s|"
        r"(?:الفصل|الباب|القسم|المبحث|المطلب)\s|"
        r"\d+[\.\)]\s[^\n]{5,})"
    )

    sections = pattern.split(text)
    sections = [s.strip() for s in sections if s.strip()]

    if len(sections) <= 1:
        return [text]

    return sections


def _chunk_by_sentences(
    text: str, max_tokens: int = 512, overlap: int = 64
) -> list[Chunk]:
    sentences = _split_sentences(text)
    if not sentences:
        return []

    chunks: list[Chunk] = []
    current_sentences: list[str] = []
    current_tokens = 0

    for sentence in sentences:
        sent_tokens = _count_tokens(sentence)

        if sent_tokens > max_tokens:
            if current_sentences:
                chunk_text = " ".join(current_sentences).strip()
                if chunk_text:
                    chunks.append(
                        Chunk(
                            text=chunk_text,
                            index=0,
                            chunk_type="semantic",
                            token_count=current_tokens,
                        )
                    )
                current_sentences = []
                current_tokens = 0

            chunks.append(
                Chunk(
                    text=sentence.strip(),
                    index=0,
                    chunk_type="semantic",
                    token_count=sent_tokens,
                )
            )
            continue

        if current_tokens + sent_tokens > max_tokens:
            chunk_text = " ".join(current_sentences).strip()
            if chunk_text:
                chunks.append(
                    Chunk(
                        text=chunk_text,
                        index=0,
                        chunk_type="semantic",
                        token_count=current_tokens,
                    )
                )

            overlap_sentences: list[str] = []
            overlap_tokens = 0
            for s in reversed(current_sentences):
                s_tokens = _count_tokens(s)
                if overlap_tokens + s_tokens > overlap:
                    break
                overlap_sentences.insert(0, s)
                overlap_tokens += s_tokens

            current_sentences = overlap_sentences + [sentence]
            current_tokens = overlap_tokens + sent_tokens
        else:
            current_sentences.append(sentence)
            current_tokens += sent_tokens

    if current_sentences:
        chunk_text = " ".join(current_sentences).strip()
        if chunk_text:
            chunks.append(
                Chunk(
                    text=chunk_text,
                    index=0,
                    chunk_type="semantic",
                    token_count=current_tokens,
                )
            )

    return chunks


def chunk_document(text: str) -> tuple[list[Chunk], str]:
    if not text.strip():
        return [], "fixed"

    settings = get_settings()
    config_strategy = settings.chunk_strategy.lower()

    if config_strategy == "fixed":
        strategy = "fixed"
    elif config_strategy == "semantic":
        strategy = "semantic"
    else:
        analysis = analyze_document(text)
        strategy = analysis.recommended_strategy

    if strategy == "semantic":
        chunks = chunk_semantic(text)
    else:
        chunks = chunk_fixed(text)

    if not chunks and text.strip():
        chunks = chunk_fixed(text)
        strategy = "fixed"

    return chunks, strategy
