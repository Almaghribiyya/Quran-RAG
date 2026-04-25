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
    rag_enable_mid_confidence_response: bool = Field(
        True,
        alias="RAG_ENABLE_MID_CONFIDENCE_RESPONSE",
        description=(
            "Aktifkan mode respons transisi (mid-confidence) untuk query borderline "
            "agar UX tetap nyaman tanpa mengorbankan groundedness."
        ),
    )
    rag_mid_confidence_margin: float = Field(
        0.06,
        alias="RAG_MID_CONFIDENCE_MARGIN",
        description=(
            "Jarak skor dari threshold utama yang masih dianggap borderline "
            "dan layak diberi jawaban transisi berbasis konteks terdekat."
        ),
    )
    rag_mid_confidence_min_score: float = Field(
        0.64,
        alias="RAG_MID_CONFIDENCE_MIN_SCORE",
        description=(
            "Batas bawah absolut untuk mode mid-confidence agar query dengan skor "
            "sangat rendah tetap masuk rejection ketat."
        ),
    )

    # Rate limiting per-IP untuk proteksi abuse dasar.
    rate_limit: str = Field("10/minute", alias="RATE_LIMIT")
    rate_limit_profile_header: str = Field(
        "X-Client-Profile",
        alias="RATE_LIMIT_PROFILE_HEADER",
        description=(
            "Nama header untuk membedakan profil traffic (mis. chat vs eval)."
        ),
    )
    rate_limit_chat_per_user: str = Field(
        "18/minute",
        alias="RATE_LIMIT_CHAT_PER_USER",
        description=(
            "Batas request per pengguna untuk endpoint chat live."
        ),
    )
    rate_limit_eval_per_user: str = Field(
        "6/minute",
        alias="RATE_LIMIT_EVAL_PER_USER",
        description=(
            "Batas request per pengguna untuk endpoint evaluasi."
        ),
    )
    rate_limit_ip_fallback: str = Field(
        "24/minute",
        alias="RATE_LIMIT_IP_FALLBACK",
        description=(
            "Batas fallback berbasis IP ketika identitas pengguna tidak tersedia."
        ),
    )

    # Provider-side throttle (token-bucket + burst + concurrency).
    llm_provider_chat_rpm: int = Field(
        120,
        alias="LLM_PROVIDER_CHAT_RPM",
        description="Batas request per menit ke provider LLM untuk profil chat.",
    )
    llm_provider_chat_burst: int = Field(
        3,
        alias="LLM_PROVIDER_CHAT_BURST",
        description="Burst kecil untuk menjaga UX chat tetap responsif.",
    )
    llm_provider_chat_max_concurrency: int = Field(
        4,
        alias="LLM_PROVIDER_CHAT_MAX_CONCURRENCY",
        description="Batas concurrency outbound ke provider LLM pada profil chat.",
    )
    llm_retry_max_attempts: int = Field(
        3,
        alias="LLM_RETRY_MAX_ATTEMPTS",
        description="Jumlah maksimum retry untuk error transient provider LLM.",
    )
    llm_retry_base_delay_ms: int = Field(
        600,
        alias="LLM_RETRY_BASE_DELAY_MS",
        description="Base delay retry (ms) dengan pola exponential backoff.",
    )
    llm_retry_max_delay_ms: int = Field(
        7000,
        alias="LLM_RETRY_MAX_DELAY_MS",
        description="Batas maksimum delay retry (ms).",
    )
    llm_retry_jitter_ms: int = Field(
        300,
        alias="LLM_RETRY_JITTER_MS",
        description="Jitter acak (ms) agar retry tidak serentak (thundering herd).",
    )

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
    rag_enable_ambiguous_query_rewrite: bool = Field(
        True,
        alias="RAG_ENABLE_AMBIGUOUS_QUERY_REWRITE",
        description=(
            "Aktifkan rewrite adaptif untuk query ambigu agar retrieval dense "
            "lebih relevan tanpa mengubah jalur untuk query yang sudah jelas."
        ),
    )
    rag_enable_retrieval_escalation: bool = Field(
        True,
        alias="RAG_ENABLE_RETRIEVAL_ESCALATION",
        description=(
            "Aktifkan eskalasi retrieval selektif untuk skor borderline "
            "(mis. hnsw_ef lebih tinggi atau exact terbatas)."
        ),
    )
    rag_retrieval_borderline_margin: float = Field(
        0.04,
        alias="RAG_RETRIEVAL_BORDERLINE_MARGIN",
        description=(
            "Margin skor di sekitar threshold yang dianggap borderline "
            "dan layak dievaluasi ulang dengan retrieval escalation."
        ),
    )
    rag_retrieval_escalation_hnsw_ef: int = Field(
        256,
        alias="RAG_RETRIEVAL_ESCALATION_HNSW_EF",
        description="Nilai hnsw_ef saat eskalasi retrieval dense.",
    )
    rag_retrieval_escalation_exact: bool = Field(
        False,
        alias="RAG_RETRIEVAL_ESCALATION_EXACT",
        description=(
            "Aktifkan exact search terbatas saat eskalasi retrieval "
            "untuk kasus borderline."
        ),
    )
    rag_retrieval_quality_min_hits: int = Field(
        2,
        alias="RAG_RETRIEVAL_QUALITY_MIN_HITS",
        description=(
            "Jumlah minimum evidence chunk kuat yang diharapkan dari retrieval."
        ),
    )
    rag_retrieval_quality_floor_score: float = Field(
        0.62,
        alias="RAG_RETRIEVAL_QUALITY_FLOOR_SCORE",
        description=(
            "Batas skor minimum untuk menganggap chunk sebagai evidence "
            "yang layak dipakai menjawab."
        ),
    )
    rag_enable_context_extractive_compression: bool = Field(
        True,
        alias="RAG_ENABLE_CONTEXT_EXTRACTIVE_COMPRESSION",
        description=(
            "Aktifkan kompresi konteks extractive sebelum prompt LLM agar "
            "konteks padat bukti, bukan narasi panjang."
        ),
    )
    rag_context_evidence_sentences_per_field: int = Field(
        2,
        alias="RAG_CONTEXT_EVIDENCE_SENTENCES_PER_FIELD",
        description=(
            "Jumlah kalimat evidence yang dipertahankan per field konteks "
            "saat kompresi extractive."
        ),
    )
    rag_context_reorder_for_lost_middle: bool = Field(
        True,
        alias="RAG_CONTEXT_REORDER_FOR_LOST_MIDDLE",
        description=(
            "Atur ulang urutan chunk agar evidence terpenting tampil di awal/akhir "
            "untuk mitigasi lost in the middle."
        ),
    )
    rag_enable_style_rewrite: bool = Field(
        True,
        alias="RAG_ENABLE_STYLE_REWRITE",
        description=(
            "Aktifkan lapis rewrite gaya bahasa setelah jawaban faktual inti, "
            "dengan larangan menambah klaim baru."
        ),
    )
    rag_enable_style_rewrite_stream: bool = Field(
        False,
        alias="RAG_ENABLE_STYLE_REWRITE_STREAM",
        description=(
            "Aktifkan style rewrite untuk respons streaming. Default dimatikan "
            "agar latensi token stream tetap stabil."
        ),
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
