# WHY: `main.py` hanya untuk application composition (startup, middleware,
# router wiring). Business logic tetap di service layer agar mudah diuji.

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from app.config import get_settings
from app.dependencies import init_services
from app.routers import health, ask
from app.routers.ask import limiter

# WHY: Format log konsisten memudahkan tracing antar layer di runtime.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(name)s │ %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Muat semua resource berat saat startup seperti model embedding,
    koneksi llm, dan qdrant. Pakai lifespan supaya terkontrol dan
    bisa di-log dengan jelas kapan selesainya."""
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
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# WHY: Frontend mobile/web berjalan di origin berbeda saat development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Fallback handler untuk exception tak tertangani.

    WHY: Menjaga kontrak response JSON agar klien tidak menerima HTML error page.
    """
    logger.error("Unhandled Exception on %s %s: %s", request.method, request.url.path, str(exc))
    return JSONResponse(
        status_code=500,
        content={"status": "error", "message": "Terjadi kesalahan internal sistem."},
    )


# Router registration dipisah agar mudah menambah modul endpoint baru.
app.include_router(health.router)
app.include_router(ask.router)
