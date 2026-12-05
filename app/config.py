from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Claude
    anthropic_model: str = "claude-opus-5-5"
    effort: str = "medium"  # low | medium | high | xhigh | max
    max_tokens: int = 16000

    # Retrieval
    embedder: str = "fastembed"  # "fastembed" (semantic, local ONNX) or "hashing" (no download, for tests/offline)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    chunk_size: int = 800  # characters
    chunk_overlap: int = 150
    top_k: int = 5

    data_dir: Path = Path("data")
    max_upload_mb: int = 20


@lru_cache
def get_settings() -> Settings:
    return Settings()
