from datetime import datetime

from pydantic import BaseModel


class UploadResponse(BaseModel):
    document_id: str
    name: str
    chunk_count: int
    chunk_strategy: str  # "fixed" or "semantic"
    status: str


class QueryRequest(BaseModel):
    question: str
    document_id: str | None = None
    top_k: int = 5


class ChunkResult(BaseModel):
    text: str
    score: float
    chunk_type: str
    document_name: str
    chunk_index: int


class QueryResponse(BaseModel):
    answer: str
    chunks: list[ChunkResult]


class DocumentInfo(BaseModel):
    id: str
    name: str
    file_type: str
    file_size: int | None = None
    chunk_count: int
    chunk_strategy: str | None = None
    status: str
    created_at: datetime


class BenchmarkResponse(BaseModel):
    metrics: dict
    ran_at: datetime | None = None
