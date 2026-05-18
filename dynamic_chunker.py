import re
from typing import Callable, Dict, List, Optional

from .chunker import Chunk, Chunker


class DynamicChunker(Chunker):
    SPLIT_PATTERNS = [r"\n\n+", r"\n", r"(?<=[\.\!\?\u061F\u061B\u060C])", r"\s+"]

    def __init__(self, max_chars: int = 1200, overlap_sentences: int = 1):
        self.max_chars = max_chars
        self.overlap_sentences = overlap_sentences

    def _recursive_split(self, text: str) -> List[str]:
        text = text.strip()
        if len(text) <= self.max_chars:
            return [text]

        for pattern in self.SPLIT_PATTERNS:
            parts = [part.strip() for part in re.split(pattern, text) if part.strip()]
            if len(parts) > 1:
                split_results: List[str] = []
                for part in parts:
                    split_results.extend(self._recursive_split(part))
                return split_results

        return [text]

    def _join_with_overlap(self, segments: List[str]) -> List[str]:
        chunks: List[str] = []
        current = []
        current_len = 0

        for segment in segments:
            segment_len = len(segment)
            if current_len + segment_len > self.max_chars and current:
                chunks.append(" ".join(current).strip())
                if self.overlap_sentences > 0:
                    overlap = current[-self.overlap_sentences :]
                    current = overlap.copy()
                    current_len = sum(len(part) + 1 for part in current)
                else:
                    current = []
                    current_len = 0

            current.append(segment)
            current_len += segment_len + 1

        if current:
            chunks.append(" ".join(current).strip())

        return [chunk for chunk in chunks if chunk]

    def chunk(
        self,
        text: str,
        source: str,
        page_number: int = 1,
        hierarchical: bool = False,
        summarize_fn: Optional[Callable[[str], str]] = None,
    ) -> List[Chunk]:
        segments = self._recursive_split(text)
        chunk_texts = self._join_with_overlap(segments)

        chunks: List[Chunk] = []
        for chunk_index, chunk_text in enumerate(chunk_texts):
            chunk_meta: Dict[str, object] = {
                "source": source,
                "page_number": page_number,
                "chunk_index": chunk_index,
                "chunk_type": "dynamic",
                "segment_count": len(segments),
            }
            chunks.append(Chunk(text=chunk_text, metadata=chunk_meta))

        if hierarchical and summarize_fn:
            return chunks + self.build_hierarchical_chunks(chunks, summarize_fn)

        return chunks
