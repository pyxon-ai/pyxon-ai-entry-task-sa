from typing import Any, Dict, List, Optional

from langchain.llms.base import LLM
from langchain.prompts import PromptTemplate
from .storage.storage_manager import StorageManager


DEFAULT_PROMPT = """You are an expert Arabic document assistant.
Use only the provided context to answer the question.
If the answer is not contained in the context, say you do not know.

Context:
{context}

Question:
{question}

Answer:"""


class QAEngine:
    def __init__(self, storage_manager: StorageManager, llm: LLM, prompt_template: Optional[PromptTemplate] = None):
        self.storage_manager = storage_manager
        self.llm = llm
        self.prompt_template = prompt_template or PromptTemplate(template=DEFAULT_PROMPT, input_variables=["context", "question"])

    def retrieve(self, question: str, metadata_filters: Optional[Dict[str, Any]] = None, top_k: int = 5) -> List[Dict[str, Any]]:
        return self.storage_manager.hybrid_search(query=question, metadata_filters=metadata_filters, top_k=top_k)

    def answer_question(self, question: str, metadata_filters: Optional[Dict[str, Any]] = None, top_k: int = 5) -> str:
        retrieved = self.retrieve(question, metadata_filters=metadata_filters, top_k=top_k)
        if not retrieved:
            return "لا توجد معلومات كافية للإجابة على هذا السؤال."

        context = self.storage_manager.get_context_from_results(retrieved)
        prompt = self.prompt_template.format(context=context, question=question)
        return self.llm(prompt)
