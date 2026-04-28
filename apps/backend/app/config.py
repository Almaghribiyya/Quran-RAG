"""
Why: File ini berfungsi sebagai single source of truth untuk konfigurasi backend. Menjaga API publik yang sama (`Settings`, `get_settings`) sambil memecah definisi field ke section mixin agar file inti tetap ringkas.
Kegunaan & Manfaat: Menyediakan akses tersentralisasi terhadap seluruh variabel lingkungan yang telah divalidasi dan diubah ke tipe data yang sesuai, sehingga komponen lain tidak perlu memparsing `.env` secara manual.

Referensi & Dependensi:
- Pydantic Settings: https://docs.pydantic.dev/latest/concepts/pydantic_settings/
- Python functools lru_cache: https://docs.python.org/3/library/functools.html#functools.lru_cache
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
    """
    Semua pengaturan aplikasi dimuat dari environment variable.
    Tujuan: Menyatukan berbagai section konfigurasi ke dalam satu instance objek yang valid dan ter-type checking.
    """

    model_config = {
        "env_file": str(Path(__file__).resolve().parent.parent / ".env"),
        "env_file_encoding": "utf-8",
        "extra": "ignore",
        "populate_by_name": True,
    }


@lru_cache()
def get_settings() -> Settings:
    """
    Return singleton `Settings` agar parsing file .env dan validasi tidak berulang pada setiap request.
    Tujuan: Optimasi performa instansiasi konfigurasi dengan teknik caching.
    """
    return Settings()
