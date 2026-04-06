# WHY: Middleware ini memverifikasi Firebase ID token di boundary request,
# sehingga endpoint bisnis tetap bersih dari detail autentikasi provider.

import logging
from typing import Optional

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

# WHY: Lazy init menghindari kegagalan startup ketika endpoint publik
# (mis. `/health`) dipakai tanpa kebutuhan auth.
_firebase_app_initialized = False
_security = HTTPBearer(auto_error=False)


def _ensure_firebase_initialized(settings: Settings) -> None:
    """Inisialisasi firebase admin sdk satu kali saja.
    Kalau sudah pernah dipanggil, langsung skip."""
    global _firebase_app_initialized
    if _firebase_app_initialized:
        return

    try:
        import firebase_admin
        from firebase_admin import credentials as fb_credentials

        options = (
            {"projectId": settings.firebase_project_id}
            if settings.firebase_project_id
            else None
        )

        if settings.firebase_credentials_path:
            cred = fb_credentials.Certificate(settings.firebase_credentials_path)
            firebase_admin.initialize_app(cred, options=options)
        else:
            # Fallback ke ADC (Application Default Credentials).
            firebase_admin.initialize_app(options=options)

        _firebase_app_initialized = True
        logger.info("Firebase Admin SDK initialized successfully.")
    except Exception as e:
        logger.error("Gagal inisialisasi Firebase Admin SDK: %s", str(e))
        raise


async def verify_firebase_token(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_security),
    settings: Settings = Depends(get_settings),
) -> Optional[dict]:
    """Verifikasi Firebase ID token dari header Authorization.

    Return:
    - decoded token dict jika valid
    - None jika `AUTH_ENABLED=false`
    Raise 401 bila token hilang/tidak valid/kedaluwarsa.
    """

    # WHY: Mode dev lokal tanpa Firebase harus tetap bisa uji endpoint.
    if not settings.auth_enabled:
        return None

    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token autentikasi tidak ditemukan. Silakan login terlebih dahulu.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = credentials.credentials

    try:
        _ensure_firebase_initialized(settings)
        from firebase_admin import auth as fb_auth

        decoded_token = fb_auth.verify_id_token(
            token,
            clock_skew_seconds=60,
        )
        logger.info("Token valid untuk user: %s", decoded_token.get("uid", "unknown"))
        return decoded_token

    except Exception as e:
        # WHY: Pesan spesifik membantu UX klien (mis. trigger login ulang).
        error_msg = str(e).lower()
        if "used too early" in error_msg or "clock" in error_msg:
            detail = (
                "Waktu perangkat/server belum sinkron. "
                "Silakan aktifkan setelan waktu otomatis lalu coba lagi."
            )
        elif "expired" in error_msg:
            detail = "Token telah kedaluwarsa. Silakan login ulang."
        elif "invalid" in error_msg or "decode" in error_msg:
            detail = "Token tidak valid."
        else:
            detail = "Gagal memverifikasi token autentikasi."

        logger.warning("Firebase token verification failed: %s", str(e))
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=detail,
            headers={"WWW-Authenticate": "Bearer"},
        )
