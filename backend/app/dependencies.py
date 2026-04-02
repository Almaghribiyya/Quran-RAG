# WHY: Dependency container ini memastikan resource berat dibuat sekali saat
# startup lalu di-inject ke endpoint via `Depends`.

import logging
from functools import lru_cache

from app.config import Settings, get_settings
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMService
from app.services.rag_service import RAGService

logger = logging.getLogger(__name__)

# Singleton service holder untuk lifecycle aplikasi.
_embedding_service: EmbeddingService | None = None
_llm_service: LLMService | None = None
_rag_service: RAGService | None = None


def _ensure_services_initialized(settings: Settings | None = None) -> None:
    """Inisialisasi service berat secara lazy saat pertama kali dibutuhkan."""
    global _embedding_service, _llm_service, _rag_service

    if _rag_service is not None:
        return

    effective_settings = settings or get_settings()
    logger.info("Lazy-initializing services on first access...")

    _embedding_service = EmbeddingService(effective_settings)
    _llm_service = LLMService(effective_settings)
    _rag_service = RAGService(
        embedding_service=_embedding_service,
        llm_service=_llm_service,
        settings=effective_settings,
    )

    logger.info("All services initialized successfully.")


def init_services(settings: Settings) -> None:
    """Inisialisasi semua service berat saat aplikasi pertama kali jalan.
    Dipanggil dari lifespan event di main.py."""
    _ensure_services_initialized(settings)


def get_rag_service() -> RAGService:
    """Dependency provider untuk `RAGService`.

    WHY: Fail-fast jika startup belum menginisialisasi service.
    """
    if _rag_service is None:
        _ensure_services_initialized()
    return _rag_service


def get_embedding_service() -> EmbeddingService:
    """Dependency provider untuk `EmbeddingService` (mis. health check)."""
    if _embedding_service is None:
        _ensure_services_initialized()
    return _embedding_service
