import math
import re
from enum import Enum
from typing import Dict, Optional


class ChunkingStrategy(Enum):
    FIXED = "fixed"
    DYNAMIC = "dynamic"


class SemanticAnalyzer:
    """Analyze document characteristics and choose a chunking strategy."""

    NUMERIC_RATIO_THRESHOLD = 0.12
    SHORT_LINE_RATIO_THRESHOLD = 0.55
    SENTENCE_DENSITY_THRESHOLD = 1.0

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}

    @staticmethod
    def _entropy(text: str) -> float:
        if not text:
            return 0.0

        frequencies = {}
        for character in text:
            frequencies[character] = frequencies.get(character, 0) + 1

        total = len(text)
        return -sum((count / total) * math.log2(count / total) for count in frequencies.values())

    @staticmethod
    def _sentence_density(text: str) -> float:
        sentences = re.split(r"[\.\!\?\u061F\u061B\u060C]+", text)
        sentences = [s.strip() for s in sentences if s.strip()]
        paragraphs = [p for p in text.split("\n\n") if p.strip()]
        if not paragraphs or not sentences:
            return 0.0
        return len(sentences) / len(paragraphs)

    @staticmethod
    def _line_density(text: str) -> float:
        lines = [line for line in text.splitlines() if line.strip()]
        if not lines:
            return 0.0
        short_lines = [line for line in lines if len(line.strip()) <= 80]
        return len(short_lines) / len(lines)

    @staticmethod
    def _numeric_ratio(text: str) -> float:
        digits = sum(1 for ch in text if ch.isdigit())
        return digits / max(len(text), 1)

    def analyze(self, text: str) -> ChunkingStrategy:
        """Choose between fixed and dynamic chunking based on content characteristics."""
        entropy = self._entropy(text)
        sentence_density = self._sentence_density(text)
        line_density = self._line_density(text)
        numeric_ratio = self._numeric_ratio(text)

        if line_density >= self.SHORT_LINE_RATIO_THRESHOLD or numeric_ratio >= self.NUMERIC_RATIO_THRESHOLD:
            return ChunkingStrategy.FIXED

        if sentence_density > self.SENTENCE_DENSITY_THRESHOLD and entropy >= 3.5:
            return ChunkingStrategy.DYNAMIC

        return ChunkingStrategy.FIXED
