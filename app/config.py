from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "agentic-rag-eval-platform"
    vector_dim: int = 256
    chunk_size_chars: int = 420
    chunk_overlap_chars: int = 60
    rrf_k: int = 60
    bm25_weight: float = 0.55
    vector_weight: float = 0.45
    cache_similarity_threshold: float = 0.92
    cache_ttl_seconds: int = 300
    cache_max_entries: int = 512
    min_confidence_score: float = 0.012
    default_top_k: int = 5
    storage_backend: str = "memory"
    database_url: str = "postgresql://postgres:postgres@postgres:5432/rag_eval"
    redis_url: str = "redis://redis:6379/0"


def get_settings() -> Settings:
    return Settings()
