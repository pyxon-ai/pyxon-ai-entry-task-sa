from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    jina_api_key: str = ""
    jina_base_url: str = "https://api.jina.ai/v1"
    jina_model: str = "jina-embeddings-v4"
    jina_dimensions: int = 1024
    jina_batch_size: int = 64

    milvus_uri: str = ""
    milvus_token: str = ""
    milvus_collection: str = "chunks"

    supabase_url: str = ""
    supabase_key: str = ""

    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    llm_base_url: str = "https://api.openai.com/v1"

    cors_origins: list[str] = [
        "http://localhost:5173",
        "https://pyxon-rag-production-2433.up.railway.app",
    ]
    max_file_size_mb: int = 50
    enable_reranker: bool = False
    chunk_strategy: str = "auto"
    search_strategy: str = "hybrid"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


@lru_cache
def get_settings() -> Settings:
    return Settings()
