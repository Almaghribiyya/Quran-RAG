"""
Why: Endpoint health bersifat publik untuk observability dan readiness checks.
Kegunaan & Manfaat: Menyediakan rute ringan untuk dipanggil oleh load balancer atau alat monitoring (seperti Docker healthcheck atau Kubernetes probes) untuk memverifikasi apakah service sedang hidup (liveness) dan siap menerima traffic (readiness).

Referensi & Dependensi:
- FastAPI Router: https://fastapi.tiangolo.com/tutorial/bigger-applications/
"""

from fastapi import APIRouter, Depends

from app.config import Settings, get_settings
from app.dependencies import get_embedding_service
from app.models.schemas import HealthResponse
from app.services.embedding_service import EmbeddingService

router = APIRouter(tags=["Health Check"])


@router.get("/", response_model=HealthResponse)
async def root(settings: Settings = Depends(get_settings)):
    """
    Liveness endpoint sederhana (backend process hidup).
    Tujuan: Menampilkan pesan sambutan dan verifikasi dasar bahwa HTTP server (Uvicorn) sedang menerima koneksi.
    """
    return HealthResponse(
        status="ok",
        message="Qur'an RAG Backend is running. Kunjungi /docs untuk dokumentasi REST API.",
        version=settings.app_version,
    )


@router.get("/health", response_model=HealthResponse)
async def health_check(
    settings: Settings = Depends(get_settings),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
):
    """
    Readiness endpoint: verifikasi konektivitas service inti.
    Tujuan: Mengecek apakah layanan dependen utama (Qdrant Vector Database) bisa dijangkau sebelum mengarahkan traffic pengguna ke server ini.
    """
    qdrant_ok = embedding_service.health_check()
    if qdrant_ok:
        return HealthResponse(
            status="ok",
            message="Semua layanan berjalan normal.",
            version=settings.app_version,
        )
    return HealthResponse(
        status="degraded",
        message="Qdrant vector database tidak dapat dihubungi.",
        version=settings.app_version,
    )
