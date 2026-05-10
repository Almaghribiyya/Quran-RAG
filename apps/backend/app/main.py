"""
Why: `main.py` bertindak murni sebagai application composition root (tempat mendaftarkan startup event, middleware, exception handler, dan router).
Kegunaan & Manfaat: Memisahkan wiring framework dari business logic (service layer) agar backend mudah di-test dan di-maintain.

Referensi & Dependensi:
- FastAPI Application: https://fastapi.tiangolo.com/reference/fastapi/
- FastAPI Lifespan Events: https://fastapi.tiangolo.com/advanced/events/
- SlowAPI (Rate Limiter): https://slowapi.readthedocs.io/en/latest/
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from slowapi.errors import RateLimitExceeded

from app.config import get_settings
from app.dependencies import init_services
from app import messages
from app.routers import health, ask, vector_debug, dev
from app.routers.ask import limiter

# WHY: Format log konsisten memudahkan tracing antar layer di runtime.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(name)s │ %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def _http_error_payload(exc: HTTPException) -> dict:
    detail = exc.detail
    message = ""
    payload: dict = {"status": "error"}

    if isinstance(detail, dict):
        message = str(detail.get("message") or "").strip()
        if detail:
            payload["detail"] = detail
        code = str(detail.get("code") or "").strip()
        if code:
            payload["code"] = code
    else:
        message = str(detail or "").strip()
        if message:
            payload["detail"] = message

    if not message:
        message = messages.GENERIC_INVALID_REQUEST_MESSAGE

    payload["message"] = message
    return payload


@asynccontextmanager
async def lifespan(application: FastAPI):
    """
    Muat semua resource berat saat startup (model embedding, koneksi LLM, Qdrant client).
    Tujuan: Memastikan inisialisasi terkontrol penuh sebelum request pertama dilayani (Ready State).
    """
    settings = get_settings()
    logger.info("=" * 60)
    logger.info("STARTING %s v%s", settings.app_title, settings.app_version)
    logger.info("=" * 60)

    logger.info("Service initialization mode: eager on startup.")
    init_services(settings)

    logger.info("Auth enabled: %s", settings.auth_enabled)
    logger.info("Similarity threshold: %.2f", settings.similarity_threshold)
    logger.info(
        "Rate limit profile header=%s chat=%s eval=%s ip_fallback=%s",
        settings.rate_limit_profile_header,
        settings.rate_limit_chat_per_user,
        settings.rate_limit_eval_per_user,
        settings.rate_limit_ip_fallback,
    )
    logger.info("Application ready to serve requests.")
    logger.info("=" * 60)

    # FastAPI melayani request selama context ini aktif.
    yield

    logger.info("Shutting down application.")


# Settings dibaca sekali via cache pydantic-settings.
settings = get_settings()

# WARNING: Limiter harus singleton (shared dengan router) agar state quota konsisten.

app = FastAPI(
    title=settings.app_title,
    description=settings.app_description,
    version=settings.app_version,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Register limiter + handler global 429.
app.state.limiter = limiter

# WHY: Frontend mobile/web berjalan di origin berbeda saat development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """
    Menormalkan HTTPException agar klien selalu menerima `status` dan `message`.
    Tujuan: Mengurangi percabangan parsing error di frontend tanpa memutus kompatibilitas field `detail` lama.
    """
    logger.warning("HTTPException on %s %s: %s", request.method, request.url.path, exc.detail)
    return JSONResponse(
        status_code=exc.status_code,
        content=_http_error_payload(exc),
        headers=exc.headers,
    )


@app.exception_handler(RequestValidationError)
async def request_validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
):
    """
    Menormalkan error validasi request FastAPI/Pydantic agar klien tidak menerima
    detail teknis mentah tanpa field `message`.
    """
    logger.warning(
        "RequestValidationError on %s %s: %s",
        request.method,
        request.url.path,
        exc.errors(),
    )
    return JSONResponse(
        status_code=422,
        content={
            "status": "error",
            "message": messages.build_validation_error_message(exc.errors()),
            "detail": exc.errors(),
        },
    )


@app.exception_handler(RateLimitExceeded)
async def rate_limit_exception_handler(request: Request, exc: RateLimitExceeded):
    """
    Menyajikan pesan 429 yang ramah dan seragam.
    Tujuan: Menyatukan nada pesan rate-limit dengan error API lain yang ditampilkan ke pengguna.
    """
    logger.warning("Rate limit exceeded on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=429,
        content={
            "status": "error",
            "message": messages.RATE_LIMIT_MESSAGE,
            "detail": str(exc),
        },
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """
    Fallback handler untuk exception tak tertangani.
    Tujuan: Menjaga format response tetap JSON (menggantikan HTML default) agar client app tidak crash saat terjadi uncaught exception.
    """
    logger.error("Unhandled Exception on %s %s: %s", request.method, request.url.path, str(exc))
    return JSONResponse(
        status_code=500,
        content={"status": "error", "message": messages.INTERNAL_SERVER_ERROR_MESSAGE},
    )


# Router registration dipisah agar mudah menambah modul endpoint baru.
app.include_router(health.router)
app.include_router(ask.router)
app.include_router(vector_debug.router)
app.include_router(dev.router)
