"""Single source of truth konfigurasi backend.

WHY:
- Menjaga API publik yang sama (`Settings`, `get_settings`) sambil
  memecah definisi field ke section mixin agar file inti tetap ringkas.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings

from app.config_sections import (
    AppMetadataSettings,
    AuthAndCorsSettings,
    DenseRetrievalSettings,
    EmbeddingSettings,
    LLMSettings,
    ProviderThrottleSettings,
    RAGPromptSettings,
    RateLimitSettings,
    VectorStoreSettings,
)


class Settings(
    AppMetadataSettings,
    VectorStoreSettings,
    EmbeddingSettings,
    LLMSettings,
    DenseRetrievalSettings,
    RateLimitSettings,
    ProviderThrottleSettings,
    AuthAndCorsSettings,
    RAGPromptSettings,
    BaseSettings,
):
    """Semua pengaturan aplikasi dimuat dari environment variable."""

    model_config = {
        "env_file": str(Path(__file__).resolve().parent.parent / ".env"),
        "env_file_encoding": "utf-8",
        "extra": "ignore",
        "populate_by_name": True,
    }


@lru_cache()
def get_settings() -> Settings:
    """Return singleton `Settings` agar parsing env tidak berulang."""
    return Settings()
