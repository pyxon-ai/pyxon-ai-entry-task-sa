import logging

from fastapi import APIRouter, HTTPException, UploadFile

from app.config import get_settings
from app.db.supabase import get_supabase_client
from app.models.schemas import UploadResponse
from app.services.chunking import chunk_document
from app.services.embedding import embed_texts
from app.services.extraction import extract_text
from app.services.vector_store import insert_chunks

logger = logging.getLogger(__name__)

router = APIRouter(tags=["upload"])

_ALLOWED_TYPES = {"pdf", "docx", "txt"}


def _get_file_type(filename: str) -> str:
    if not filename:
        raise HTTPException(status_code=400, detail="No filename provided")
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in _ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {ext}. Allowed: {', '.join(_ALLOWED_TYPES)}",
        )
    return ext


@router.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile) -> UploadResponse:
    settings = get_settings()
    supabase = get_supabase_client()

    file_type = _get_file_type(file.filename or "")

    file_bytes = await file.read()
    file_size = len(file_bytes)

    if file_size > settings.max_file_size_mb * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum size: {settings.max_file_size_mb}MB",
        )

    doc_record = (
        supabase.table("documents")
        .insert(
            {
                "name": file.filename,
                "file_type": file_type,
                "file_size": file_size,
                "status": "processing",
            }
        )
        .execute()
    )
    document_id = doc_record.data[0]["id"]

    try:
        raw_text = await extract_text(file_bytes, file_type)
        if not raw_text.strip():
            raise HTTPException(
                status_code=400, detail="No text could be extracted from the file"
            )

        chunks, strategy = chunk_document(raw_text)

        if not chunks:
            raise HTTPException(status_code=400, detail="Document produced no chunks")

        chunk_texts = [c.text for c in chunks]
        dense_vectors = await embed_texts(chunk_texts, task="retrieval.passage")

        chunk_types = [c.chunk_type for c in chunks]
        milvus_ids = await insert_chunks(
            document_id, chunk_texts, dense_vectors, chunk_types
        )

        chunk_records = [
            {
                "document_id": document_id,
                "chunk_index": c.index,
                "text": c.text,
                "chunk_type": c.chunk_type,
                "token_count": c.token_count,
                "milvus_id": milvus_ids[i] if i < len(milvus_ids) else None,
            }
            for i, c in enumerate(chunks)
        ]
        supabase.table("chunks").insert(chunk_records).execute()

        supabase.table("documents").update(
            {
                "chunk_count": len(chunks),
                "chunk_strategy": strategy,
                "status": "ready",
            }
        ).eq("id", document_id).execute()

        logger.info(
            "Document %s uploaded: %d chunks (%s strategy)",
            document_id,
            len(chunks),
            strategy,
        )

        return UploadResponse(
            document_id=document_id,
            name=file.filename or "",
            chunk_count=len(chunks),
            chunk_strategy=strategy,
            status="ready",
        )

    except HTTPException:
        supabase.table("documents").update({"status": "error"}).eq(
            "id", document_id
        ).execute()
        raise
    except Exception as e:
        logger.error("Upload failed for document %s: %s", document_id, e)
        supabase.table("documents").update({"status": "error"}).eq(
            "id", document_id
        ).execute()
        raise HTTPException(status_code=500, detail=f"Upload processing failed: {e}")
