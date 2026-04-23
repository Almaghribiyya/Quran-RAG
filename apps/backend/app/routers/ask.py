# WHY: Router ini menjadi transport layer endpoint Q&A (JSON + SSE),
# sementara retrieval/generation tetap dipusatkan di `RAGService`.

import json
import logging

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from slowapi import Limiter
from slowapi.util import get_remote_address

from app.dependencies import get_rag_service
from app.middleware.firebase_auth import verify_firebase_token
from app.models.schemas import QueryRequest, ErrorResponse
from app.services.rag_service import (
    RAGService,
    SessionBudgetExceededError,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["Q&A Al-Qur'an"])

# WARNING: Limiter wajib singleton dan dibagi dengan `main.py` agar quota IP
# tidak terpecah antar instance.
limiter = Limiter(key_func=get_remote_address)


@router.post(
    "/ask/stream",
    summary="Tanya Jawab Al-Qur'an (Streaming)",
    description=(
        "Sama seperti /ask tapi mengembalikan SSE stream. "
        "Event types: 'referensi', 'token', 'done', 'complete'."
    ),
    responses={
        401: {"model": ErrorResponse},
        429: {"description": "Rate limit exceeded."},
    },
)
@limiter.limit("10/minute")
async def ask_quran_stream(
    request: Request,
    payload: QueryRequest,
    user: dict = Depends(verify_firebase_token),
    rag_service: RAGService = Depends(get_rag_service),
):
    """Endpoint ask streaming berbasis SSE.

    Event sequence: referensi -> token* -> done -> complete.
    """
    uid = user.get("uid", "anonymous") if user else "auth-disabled"
    logger.info("Stream dari user=%s: '%s'", uid, payload.pertanyaan[:80])
    try:
        rag_service.ensure_session_budget(
            pertanyaan=payload.pertanyaan,
            riwayat_percakapan=payload.riwayat_percakapan or None,
            session_total_chars=payload.session_total_chars,
        )
    except SessionBudgetExceededError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "session_budget_exceeded",
                "message": str(exc),
            },
        ) from exc

    async def _event_generator():
        # WHY: Gunakan generator async agar token dapat dikirim bertahap.
        async for event in rag_service.stream_answer(
            pertanyaan=payload.pertanyaan,
            top_k=payload.top_k,
            riwayat_percakapan=payload.riwayat_percakapan or None,
        ):
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
