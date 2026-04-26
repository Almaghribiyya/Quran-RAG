# WHY: Router ini menjadi transport layer endpoint Q&A (JSON + SSE),
# sementara retrieval/generation tetap dipusatkan di `RAGService`.

import base64
import json
import logging

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from slowapi import Limiter
from slowapi.util import get_remote_address

from app.config import get_settings
from app.dependencies import get_rag_service
from app.middleware.firebase_auth import verify_firebase_token
from app.models.schemas import ErrorResponse, QueryRequest
from app.services.rag_service import RAGService, SessionBudgetExceededError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["Q&A Al-Qur'an"])
settings = get_settings()


def _decode_token_payload_segment(segment: str) -> dict:
    if not segment:
        return {}
    try:
        padded = segment + "=" * (-len(segment) % 4)
        decoded = base64.urlsafe_b64decode(padded.encode("utf-8")).decode("utf-8")
        payload = json.loads(decoded)
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def _extract_uid_from_auth_header(auth_header: str) -> str:
    value = (auth_header or "").strip()
    if not value.lower().startswith("bearer "):
        return ""
    token = value[7:].strip()
    if not token:
        return ""
    parts = token.split(".")
    if len(parts) < 2:
        return ""
    payload = _decode_token_payload_segment(parts[1])
    uid = (
        str(payload.get("sub") or "").strip()
        or str(payload.get("user_id") or "").strip()
        or str(payload.get("uid") or "").strip()
    )
    return uid


def _user_or_ip_rate_key(request: Request) -> str:
    uid = _extract_uid_from_auth_header(request.headers.get("Authorization", ""))
    if uid:
        return f"user:{uid}"
    return f"ip:{get_remote_address(request)}"


def _user_or_ip_profile_rate_key(request: Request) -> str:
    """Rate-limit key yang menyertakan profil agar limit dinamis stabil."""
    base_key = _user_or_ip_rate_key(request)
    profile_header = settings.rate_limit_profile_header
    profile = (request.headers.get(profile_header, "") or "").strip().lower()
    profile_tag = "eval" if profile == "eval" else "chat"
    return f"{base_key}|profile:{profile_tag}"


def _resolve_profile_limit(key: str) -> str:
    """SlowAPI memanggil limit provider dengan argumen `key`, bukan `request`."""
    if "|profile:eval" in (key or ""):
        return settings.rate_limit_eval_per_user
    return settings.rate_limit_chat_per_user


# WARNING: Limiter wajib singleton dan dibagi dengan `main.py` agar quota
# tidak terpecah antar instance.
limiter = Limiter(key_func=_user_or_ip_rate_key)


@router.post(
    "/ask/stream",
    summary="Tanya Jawab Al-Qur'an (Streaming)",
    description=(
        "Endpoint tanya jawab berbasis SSE stream. "
        "Event types: 'referensi', 'token', 'done', 'complete'."
    ),
    responses={
        401: {"model": ErrorResponse},
        429: {"description": "Rate limit exceeded."},
    },
)
@limiter.limit(_resolve_profile_limit, key_func=_user_or_ip_profile_rate_key)
@limiter.limit(settings.rate_limit_ip_fallback, key_func=get_remote_address)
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
            session_total_tokens=payload.session_total_tokens,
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
