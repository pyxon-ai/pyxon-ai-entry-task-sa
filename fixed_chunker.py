import math
from typing import Dict, List, Optional

from .chunker import Chunk, Chunker


class FixedChunker(Chunker):
    def __init__(self, chunk_size: int = 250, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(
        self,
        text: str,
        source: str,
        page_number: int = 1,
        hierarchical: bool = False,
        summarize_fn: Optional[callable] = None,
    ) -> List[Chunk]:
        words = [word for word in text.split() if word.strip()]
        chunks: List[Chunk] = []
        start = 0
        chunk_index = 0

        while start < len(words):
            end = min(start + self.chunk_size, len(words))
            chunk_text = " ".join(words[start:end])
            metadata: Dict[str, object] = {
                "source": source,
                "page_number": page_number,
                "chunk_index": chunk_index,
                "chunk_type": "fixed",
                "source_length": len(text),
            }
            chunks.append(Chunk(text=chunk_text, metadata=metadata))
            start += max(self.chunk_size - self.overlap, 1)
            chunk_index += 1

        if hierarchical and summarize_fn:
            return chunks + self.build_hierarchical_chunks(chunks, summarize_fn)

        return chunks
