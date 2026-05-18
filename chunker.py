from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional


@dataclass
class Chunk:
    text: str
    metadata: Dict[str, Any]


class Chunker(ABC):
    @abstractmethod
    def chunk(
        self,
        text: str,
        source: str,
        page_number: int = 1,
        hierarchical: bool = False,
        summarize_fn: Optional[Callable[[str], str]] = None,
    ) -> List[Chunk]:
        raise NotImplementedError

    def build_hierarchical_chunks(
        self,
        base_chunks: List[Chunk],
        summarize_fn: Callable[[str], str],
        group_size: int = 3,
    ) -> List[Chunk]:
        if summarize_fn is None:
            raise ValueError("summarize_fn must be provided for hierarchical chunking")

        summary_chunks: List[Chunk] = []
        for group_index in range(0, len(base_chunks), group_size):
            group = base_chunks[group_index : group_index + group_size]
            combined_text = "\n\n".join(chunk.text for chunk in group)
            summary_text = summarize_fn(combined_text)
            summary_meta = {
                "source": group[0].metadata.get("source"),
                "page_number": group[0].metadata.get("page_number"),
                "chunk_type": "summary",
                "chunk_group_index": group_index // group_size,
                "child_chunk_count": len(group),
            }
            summary_chunks.append(Chunk(text=summary_text, metadata=summary_meta))

        return summary_chunks
