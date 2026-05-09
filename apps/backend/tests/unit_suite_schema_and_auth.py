import base64
import json

import pytest
from pydantic import ValidationError

from unit_suite_support import ROOT_DIR  # noqa: F401
from app.models.schemas import QueryRequest, RiwayatItem
from app.routers import ask as ask_router


def test_riwayat_item_normalizes_alias_fields():
    item = RiwayatItem(role="assistant", content=" Penjelasan singkat ")
    assert item.peran == "ai"
    assert item.konten == "Penjelasan singkat"


def test_query_request_accepts_history_alias_and_session_alias():
    req = QueryRequest(
        question=" Apa hukum riba? ",
        topK=3,
        history=[{"role": "user", "content": "Apa itu riba?"}],
        sessionTotalChars=900,
        sessionTotalTokens=200,
    )
    assert req.pertanyaan == "Apa hukum riba?"
    assert req.top_k == 3
    assert req.session_total_chars == 900
    assert req.session_total_tokens == 200


def test_query_request_rejects_invalid_top_k():
    with pytest.raises(ValidationError):
        QueryRequest(pertanyaan="Jelaskan riba", top_k=6)


def test_extract_uid_from_auth_header_reads_sub_claim():
    header = base64.urlsafe_b64encode(json.dumps({"alg": "none"}).encode()).decode().rstrip("=")
    payload = base64.urlsafe_b64encode(json.dumps({"sub": "user-123"}).encode()).decode().rstrip("=")
    token = f"Bearer {header}.{payload}.signature"
    uid = ask_router._extract_uid_from_auth_header(token)
    assert uid == "user-123"
