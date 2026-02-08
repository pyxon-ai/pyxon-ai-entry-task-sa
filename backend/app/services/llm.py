import logging

from openai import AsyncOpenAI

from app.config import get_settings

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are a helpful Arabic document assistant. Answer the user's question based ONLY on the provided context chunks.

Rules:
- Answer in the same language as the question (Arabic or English)
- Only use information from the provided context
- If the context doesn't contain enough information, say "لا أستطيع الإجابة بناءً على المعلومات المتاحة" (I cannot answer based on the available information)
- Be concise and accurate
- Reference the chunk numbers when citing information (e.g., [مقطع 1])
"""


async def generate_answer(
    question: str,
    context_chunks: list[dict],
) -> str:
    settings = get_settings()

    client = AsyncOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
    )

    context_parts = []
    for i, chunk in enumerate(context_chunks, 1):
        text = chunk.get("text", "")
        context_parts.append(f"[مقطع {i}]: {text}")

    context_str = "\n\n".join(context_parts)

    user_message = f"""Context:
{context_str}

Question: {question}

Answer based on the context above:"""

    response = await client.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.3,
        max_tokens=1024,
    )

    return response.choices[0].message.content or ""
