# WHY: Modul ini adalah single source of truth konfigurasi backend.
# Semua komponen membaca nilai dari `Settings` agar konsisten lintas layer.

import os
from pathlib import Path
from functools import lru_cache

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Semua pengaturan aplikasi dimuat dari environment variable.
    Pakai pydantic settings supaya otomatis validasi tipe data."""

    # Metadata aplikasi untuk OpenAPI docs.
    app_title: str = "Pustaka Digital Al-Qur'an API (RAG)"
    app_description: str = (
        "REST API untuk Sistem Tanya Jawab Al-Qur'an "
        "berbasis Retrieval-Augmented Generation."
    )
    app_version: str = "1.0.0"

    # Konfigurasi koneksi Qdrant vector database.
    qdrant_url: str = Field("http://localhost:6333", alias="QDRANT_URL")
    qdrant_collection: str = Field(
        "quran_hybrid_collection", alias="QDRANT_COLLECTION"
    )

    # Konfigurasi model embedding.
    embedding_model: str = Field(
        "intfloat/multilingual-e5-base", alias="EMBEDDING_MODEL"
    )
    embedding_device: str = Field("cpu", alias="EMBEDDING_DEVICE")

    # Konfigurasi provider/model LLM.
    llm_provider: str = Field("gemini", alias="LLM_PROVIDER")
    llm_fallback_provider: str = Field("", alias="LLM_FALLBACK_PROVIDER")
    gemini_api_key: str = Field("", alias="GEMINI_API_KEY")
    groq_api_key: str = Field("", alias="GROQ_API_KEY")
    llm_primary_model: str = Field("gemini-2.5-flash", alias="LLM_PRIMARY_MODEL")
    llm_fallback_model: str = Field("gemini-2.0-flash", alias="LLM_FALLBACK_MODEL")
    llm_temperature: float = Field(0.1, alias="LLM_TEMPERATURE")
    llm_max_output_tokens: int = Field(900, alias="LLM_MAX_OUTPUT_TOKENS")

    # Dense retrieval (cosine similarity).
    similarity_threshold: float = Field(
        0.78,
        alias="SIMILARITY_THRESHOLD",
        description=(
            "Skor minimum cosine similarity dari dense retrieval. "
            "Dokumen di bawah ambang ini dianggap tidak cukup relevan. "
            "Untuk E5, skor biasanya terdistribusi tinggi, sehingga threshold "
            "awal direkomendasikan pada rentang 0.75 - 0.82."
        ),
    )

    # Rate limiting per-IP untuk proteksi abuse dasar.
    rate_limit: str = Field("10/minute", alias="RATE_LIMIT")

    # Auth config.
    firebase_credentials_path: str = Field("", alias="FIREBASE_CREDENTIALS_PATH")
    firebase_project_id: str = Field("qur-an-rag", alias="FIREBASE_PROJECT_ID")
    auth_enabled: bool = Field(
        True,
        alias="AUTH_ENABLED",
        description="Nonaktifkan untuk development tanpa Firebase.",
    )

    # CORS allowlist.
    cors_origins: list[str] = Field(default=["*"], alias="CORS_ORIGINS")

    # RAG prompt/context controls (untuk optimasi token dan eksperimen A/B).
    rag_max_arabic_chars: int = Field(260, alias="RAG_MAX_ARABIC_CHARS")
    rag_max_transliteration_chars: int = Field(
        180, alias="RAG_MAX_TRANSLITERATION_CHARS"
    )
    rag_max_terjemahan_chars: int = Field(360, alias="RAG_MAX_TERJEMAHAN_CHARS")
    rag_max_tafsir_wajiz_chars: int = Field(480, alias="RAG_MAX_TAFSIR_WAJIZ_CHARS")
    rag_max_tafsir_tahlili_chars: int = Field(900, alias="RAG_MAX_TAFSIR_TAHLILI_CHARS")
    rag_max_tafsir_tahlili_compact_chars: int = Field(
        380, alias="RAG_MAX_TAFSIR_TAHLILI_COMPACT_CHARS"
    )
    rag_max_context_total_chars: int = Field(
        5200, alias="RAG_MAX_CONTEXT_TOTAL_CHARS"
    )
    rag_max_history_item_chars: int = Field(
        420, alias="RAG_MAX_HISTORY_ITEM_CHARS"
    )
    rag_max_history_total_chars: int = Field(
        6200, alias="RAG_MAX_HISTORY_TOTAL_CHARS"
    )
    rag_session_char_budget: int = Field(
        18000, alias="RAG_SESSION_CHAR_BUDGET"
    )
    rag_history_turn_limit: int = Field(
        12, alias="RAG_HISTORY_TURN_LIMIT"
    )
    rag_followup_history_turn_limit: int = Field(
        8, alias="RAG_FOLLOWUP_HISTORY_TURN_LIMIT"
    )
    rag_followup_history_item_chars: int = Field(
        320, alias="RAG_FOLLOWUP_HISTORY_ITEM_CHARS"
    )
    rag_followup_history_total_chars: int = Field(
        2800, alias="RAG_FOLLOWUP_HISTORY_TOTAL_CHARS"
    )
    rag_followup_rewrite_max_chars: int = Field(
        2600, alias="RAG_FOLLOWUP_REWRITE_MAX_CHARS"
    )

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
