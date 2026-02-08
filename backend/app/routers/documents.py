import logging

from fastapi import APIRouter, HTTPException

from app.db.supabase import get_supabase_client
from app.models.schemas import DocumentInfo
from app.services.vector_store import delete_by_document

logger = logging.getLogger(__name__)

router = APIRouter(tags=["documents"])


@router.get("/documents", response_model=list[DocumentInfo])
async def list_documents() -> list[DocumentInfo]:
    supabase = get_supabase_client()
    result = (
        supabase.table("documents").select("*").order("created_at", desc=True).execute()
    )
    return [DocumentInfo(**doc) for doc in result.data]


@router.delete("/documents/{document_id}")
async def delete_document(document_id: str) -> dict:
    supabase = get_supabase_client()

    doc = supabase.table("documents").select("id").eq("id", document_id).execute()
    if not doc.data:
        raise HTTPException(status_code=404, detail="Document not found")

    vectors_deleted = await delete_by_document(document_id)
    supabase.table("documents").delete().eq("id", document_id).execute()

    logger.info(
        "Deleted document %s (%d vectors removed)", document_id, vectors_deleted
    )

    return {
        "status": "deleted",
        "document_id": document_id,
        "vectors_removed": vectors_deleted,
    }
