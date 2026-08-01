"""
rag.py
The task asks for a system "designed for integration with RAG systems"
rather than a full production LLM integration, so this module keeps
retrieval fully self-contained (works with zero API keys) and exposes
one clear extension point -- `generate_fn` -- for plugging in whatever
LLM call the surrounding application wants to make.
"""

from __future__ import annotations

from typing import Callable, Optional

from .pipeline import DocumentPipeline

DEFAULT_PROMPT_TEMPLATE = """Answer the question using only the context below.
If the answer is not contained in the context, say so explicitly.

Respond ONLY in the same language as the question -- if the question is in
Arabic, answer entirely in Arabic; if English, answer entirely in English.
Do not mix in words or phrases from any other language.

Context:
{context}

Question: {question}
Answer:"""


class RagQueryEngine:
    def __init__(self, pipeline: DocumentPipeline,
                 generate_fn: Optional[Callable[[str], str]] = None,
                 prompt_template: str = DEFAULT_PROMPT_TEMPLATE):
        """
        pipeline:     an ingested DocumentPipeline instance
        generate_fn:  optional callable(prompt: str) -> str that calls
                      your LLM of choice (e.g. the Anthropic API). If
                      omitted, `answer()` returns retrieved context only.
        """
        self.pipeline = pipeline
        self.generate_fn = generate_fn
        self.prompt_template = prompt_template

    def retrieve(self, question: str, top_k: int = 5) -> list[dict]:
        return self.pipeline.query(question, top_k=top_k)

    def answer(self, question: str, top_k: int = 5) -> dict:
        hits = self.retrieve(question, top_k=top_k)
        context = "\n\n---\n\n".join(h["text"] for h in hits)
        prompt = self.prompt_template.format(context=context, question=question)

        if self.generate_fn is None:
            return {
                "question": question,
                "context_chunks": hits,
                "prompt": prompt,
                "answer": None,
                "note": "No generate_fn configured -- returning retrieved "
                        "context and the assembled prompt only. Pass a "
                        "generate_fn callable to RagQueryEngine to enable "
                        "full answer generation.",
            }

        try:
            answer_text = self.generate_fn(prompt)
        except Exception as exc:
            # A live demo shouldn't hard-crash because of a bad/expired key,
            # a rate limit, or a transient provider outage -- degrade to
            # retrieval-only and surface *why*, instead of raising.
            return {
                "question": question,
                "context_chunks": hits,
                "prompt": prompt,
                "answer": None,
                "note": f"LLM generation failed ({type(exc).__name__}: {exc}). "
                        f"Showing retrieved context only.",
            }
        return {
            "question": question,
            "context_chunks": hits,
            "prompt": prompt,
            "answer": answer_text,
        }
