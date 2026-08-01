"""
content_analysis.py
Genuine semantic content understanding -- topic, key concepts, and a
summary -- using the LLM to actually read the document, rather than
guessing from structural signals the way chunker.py's fixed/dynamic
decision does.

This is intentionally optional enrichment: it requires an LLM
(generate_fn) to be configured, and any failure (bad JSON back, the
call erroring, no LLM configured at all) degrades to None rather than
breaking ingestion. A document should always finish indexing and stay
searchable even if this step can't run.
"""

from __future__ import annotations

import json
from typing import Callable, Optional, TypedDict


class ContentAnalysis(TypedDict):
    topic: str
    key_concepts: list[str]
    summary: str


ANALYSIS_PROMPT_TEMPLATE = """Read the document excerpt below and identify its actual content.

Respond with ONLY valid JSON, no other text, no markdown code fences, in
exactly this shape:
{{"topic": "a few words naming the main subject", "key_concepts": ["concept one", "concept two", "concept three"], "summary": "one sentence summarizing what this document covers"}}

Respond in the same language as the document itself.

Document excerpt:
{excerpt}
"""


def _strip_code_fence(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = lines[1:] if lines[0].startswith("```") else lines
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines)
    return text.strip()


def analyze_content(
    text: str,
    generate_fn: Optional[Callable[[str], str]],
    max_chars: int = 6000,
) -> Optional[ContentAnalysis]:
    """Returns topic/key_concepts/summary, or None if no LLM is
    configured or the call/parse fails for any reason. Callers should
    treat this as optional enrichment, never a dependency for ingestion
    to succeed -- see the module docstring.
    """
    if generate_fn is None or not text.strip():
        return None

    excerpt = text[:max_chars]
    prompt = ANALYSIS_PROMPT_TEMPLATE.format(excerpt=excerpt)

    try:
        raw = generate_fn(prompt)
        data = json.loads(_strip_code_fence(raw))
    except Exception:
        return None  # malformed JSON, API error, etc. -- fail quietly

    if not isinstance(data, dict) or not data.get("topic"):
        return None

    concepts = data.get("key_concepts", [])
    if not isinstance(concepts, list):
        concepts = []

    return {
        "topic": str(data["topic"])[:200],
        "key_concepts": [str(c)[:100] for c in concepts][:8],
        "summary": str(data.get("summary", ""))[:600],
    }
