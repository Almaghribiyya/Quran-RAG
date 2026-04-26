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
    payload = {
        "question": "  Apa hukum riba menurut Al-Qur'an?  ",
        "topK": 3,
        "history": [
            {"role": "user", "content": "Apa itu riba?"},
            {"role": "assistant", "content": "Riba dilarang."},
        ],
        "sessionTotalChars": 1234,
        "sessionTotalTokens": 321,
    }

    req = QueryRequest(**payload)

    assert req.pertanyaan == "Apa hukum riba menurut Al-Qur'an?"
    assert req.top_k == 3
    assert req.session_total_chars == 1234
    assert req.session_total_tokens == 321
    assert req.riwayat_percakapan[1].peran == "ai"


def test_query_request_rejects_history_above_limit():
    payload = {
        "pertanyaan": "Jelaskan riba",
        "riwayat_percakapan": [{"peran": "user", "konten": "x"} for _ in range(25)],
    }

    with pytest.raises(ValidationError):
        QueryRequest(**payload)


def test_query_request_rejects_top_k_above_limit():
    with pytest.raises(ValidationError):
        QueryRequest(pertanyaan="Jelaskan riba", top_k=6)


def _build_fake_bearer(sub: str) -> str:
    header = base64.urlsafe_b64encode(json.dumps({"alg": "none"}).encode()).decode().rstrip("=")
    payload = base64.urlsafe_b64encode(json.dumps({"sub": sub}).encode()).decode().rstrip("=")
    return f"Bearer {header}.{payload}.signature"


def test_extract_uid_from_auth_header_reads_sub_claim():
    token = _build_fake_bearer("user-123")
    uid = ask_router._extract_uid_from_auth_header(token)

    assert uid == "user-123"


def test_resolve_profile_limit_distinguishes_eval_and_chat():
    key_eval = "user:user-123|profile:eval"
    key_chat = "user:user-123|profile:chat"

    assert ask_router._resolve_profile_limit(key_eval) == ask_router.settings.rate_limit_eval_per_user
    assert ask_router._resolve_profile_limit(key_chat) == ask_router.settings.rate_limit_chat_per_user


def test_user_or_ip_profile_rate_key_appends_profile_tag(monkeypatch):
    monkeypatch.setattr(ask_router, "_user_or_ip_rate_key", lambda _request: "user:user-123")
    req_eval = type("Req", (), {"headers": {ask_router.settings.rate_limit_profile_header: "eval"}})()
    req_default = type("Req", (), {"headers": {}})()

    assert ask_router._user_or_ip_profile_rate_key(req_eval).endswith("|profile:eval")
    assert ask_router._user_or_ip_profile_rate_key(req_default).endswith("|profile:chat")
