import logging
from contextlib import asynccontextmanager
from collections.abc import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.db.milvus import ensure_collection
from app.routers import documents, upload, query

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    logger.info("Starting Pyxon RAG API")

    if settings.milvus_uri:
        try:
            ensure_collection()
            logger.info("Milvus collection ready")
        except Exception as e:
            logger.warning("Milvus setup skipped: %s", e)
    else:
        logger.warning("MILVUS_URI not set, skipping collection setup")

    yield

    logger.info("Shutting down Pyxon RAG API")


app = FastAPI(
    title="Pyxon RAG Entry Task API",
    description="Arabic document parser with hybrid search and RAG integration.",
    version="0.1.0",
    lifespan=lifespan,
)

settings = get_settings()

# Allow all origins for testing (restrict this in production!)
ALLOWED_ORIGINS = ["*"]

logger.info(f"CORS allowed origins: {ALLOWED_ORIGINS}")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(upload.router, prefix="/api")
app.include_router(query.router, prefix="/api")
app.include_router(documents.router, prefix="/api")


@app.get("/api/health")
async def health_check() -> dict:
    return {"status": "ok"}
