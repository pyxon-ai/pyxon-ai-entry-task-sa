import logging

from fastapi import APIRouter, HTTPException

from app.db.supabase import get_supabase_client
from app.models.schemas import ChunkResult, QueryRequest, QueryResponse
from app.services.embedding import embed_query
from app.services.llm import generate_answer
from app.services.reranker import rerank
from app.services.vector_store import hybrid_search

logger = logging.getLogger(__name__)

router = APIRouter(tags=["query"])


@router.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest) -> QueryResponse:
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    query_vector = await embed_query(request.question)
    search_results = await hybrid_search(
        query_vector=query_vector,
        query_text=request.question,
        top_k=request.top_k * 4,
        document_id=request.document_id,
    )

    if not search_results:
        return QueryResponse(
            answer="لا توجد نتائج مطابقة في المستندات المتاحة.",
            chunks=[],
        )

    reranked = await rerank(
        query=request.question,
        passages=search_results,
        top_k=request.top_k,
    )

    answer = await generate_answer(
        question=request.question,
        context_chunks=reranked,
    )

    supabase = get_supabase_client()
    doc_ids = list({r["document_id"] for r in reranked if r.get("document_id")})
    doc_names = {}
    if doc_ids:
        docs = (
            supabase.table("documents").select("id, name").in_("id", doc_ids).execute()
        )
        doc_names = {d["id"]: d["name"] for d in docs.data}

    chunks = [
        ChunkResult(
            text=r["text"],
            score=r.get("rerank_score", r.get("score", 0.0)),
            chunk_type=r.get("chunk_type", ""),
            document_name=doc_names.get(r.get("document_id", ""), "Unknown"),
            chunk_index=r.get("chunk_index", 0),
        )
        for r in reranked
    ]

    return QueryResponse(answer=answer, chunks=chunks)
