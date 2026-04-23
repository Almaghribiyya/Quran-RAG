"""Stub server untuk smoke test session budget endpoint /api/ask/stream.

Server ini memakai router ask asli dengan dependency override ringan,
sehingga jalur HTTP + validasi schema + pre-check budget tetap nyata
tanpa perlu memuat model embedding/LLM penuh.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = ROOT / "apps" / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from fastapi import FastAPI
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from app.config import Settings
from app.dependencies import get_rag_service
from app.middleware.firebase_auth import verify_firebase_token
from app.routers import ask
from app.services.rag_service import RAGService


class DummyEmbedding:
    async def retrieve(self, *args, **kwargs):
        return []


class DummyLLM:
    async def generate(self, *args, **kwargs):
        return ""

    async def refine_search_query(self, *args, **kwargs):
        return ""

    async def stream_generate(self, *args, **kwargs):
        if False:
            yield ""


def create_app() -> FastAPI:
    settings = Settings(
        AUTH_ENABLED=False,
        RAG_SESSION_CHAR_BUDGET=9000,
    )
    rag = RAGService(DummyEmbedding(), DummyLLM(), settings)

    app = FastAPI()
    app.state.limiter = ask.limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    app.dependency_overrides[verify_firebase_token] = lambda: {"uid": "smoke-user"}
    app.dependency_overrides[get_rag_service] = lambda: rag
    app.include_router(ask.router)
    return app


app = create_app()
