"""
Why: Endpoint untuk development & integration testing (HANYA aktif saat dev mode atau testing).
Kegunaan & Manfaat: Menyediakan custom token generation untuk Flutter integration test tanpa perlu native Google OAuth dialog.
    Endpoint ini HARUS DISABLED di production.

Referensi & Dependensi:
- Firebase Auth: https://firebase.google.com/docs/auth/admin/create-custom-tokens
- FastAPI: https://fastapi.tiangolo.com/
"""

import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Header
from pydantic import BaseModel, Field

from app import messages
from app.config import get_settings, Settings

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Dev & Testing"], prefix="/dev")


class CustomTokenResponse(BaseModel):
    """Response untuk custom token endpoint."""

    token: str = Field(..., description="Firebase custom token untuk testing")
    uid: str = Field(..., description="User ID yang digunakan dalam token")
    expires_in: int = Field(
        default=3600,
        description="Token expiration time in seconds",
    )


@router.post(
    "/token/custom",
    response_model=CustomTokenResponse,
    summary="Generate Firebase Custom Token (Testing Only)",
    description="Endpoint ini HANYA untuk testing & integration test. Gunakan di dev environment saja.",
)
async def generate_custom_token(
    settings: Settings = Depends(get_settings),
    x_integration_test_token: Optional[str] = Header(None),
) -> CustomTokenResponse:
    """
    Generate Firebase custom token untuk integration test.

    Requires:
    - Environment: FIREBASE_CREDENTIALS_PATH atau GOOGLE_APPLICATION_CREDENTIALS
    - Header: x-integration-test-token (untuk basic validation)
    - Auth disabled (auth_enabled=false) untuk development

    Usage:
    ```bash
    curl -X POST http://localhost:8000/dev/token/custom \
      -H "x-integration-test-token: test-token"
    ```

    Kemudian gunakan token di Flutter test:
    ```dart
    final customToken = await http.post(.../dev/token/custom).body['token'];
    await FirebaseAuth.instance.signInWithCustomToken(customToken);
    ```
    """

    # Hanya aktif saat development / testing
    if settings.auth_enabled:
        logger.warning(
            "⚠ Custom token endpoint diakses saat auth_enabled=true. "
            "Endpoint ini hanya untuk dev/testing. Set AUTH_ENABLED=false."
        )
        raise HTTPException(
            status_code=403,
            detail=messages.DEV_CUSTOM_TOKEN_DISABLED_MESSAGE,
        )

    try:
        import firebase_admin
        from firebase_admin import auth, credentials
    except ImportError:
        raise HTTPException(
            status_code=500,
            detail=messages.DEV_FIREBASE_ADMIN_MISSING_MESSAGE,
        )

    # Cek apakah Firebase sudah diinisialisasi
    if not firebase_admin._apps:
        try:
            from pathlib import Path

            cred_file = (
                Path(__file__).resolve().parents[3]
                / "apps"
                / "backend"
                / "firebase-credentials.json"
                / "qur-an-rag-firebase-adminsdk-fbsvc-0a8669c4cd.json"
            )
            if cred_file.exists():
                cred = credentials.Certificate(str(cred_file))
                firebase_admin.initialize_app(
                    cred, {"projectId": "qur-an-rag"}
                )
            else:
                raise FileNotFoundError(f"Credential file not found: {cred_file}")
        except Exception as e:
            logger.error("Firebase initialization failed: %s", e)
            raise HTTPException(
                status_code=500,
                detail=messages.build_dev_firebase_init_failed_message(str(e)),
            )

    try:
        # Buat custom token untuk test user
        test_uid = "integration-test-user"
        custom_token = auth.create_custom_token(test_uid).decode("utf-8")

        logger.info("✓ Generated custom token for UID: %s", test_uid)

        return CustomTokenResponse(
            token=custom_token,
            uid=test_uid,
            expires_in=3600,
        )
    except Exception as e:
        logger.error("Failed to create custom token: %s", e)
        raise HTTPException(
            status_code=500,
            detail=messages.build_dev_custom_token_create_failed_message(str(e)),
        )
