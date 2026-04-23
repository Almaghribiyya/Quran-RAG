import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.models.schemas import QueryRequest, RiwayatItem


def test_riwayat_item_normalizes_assistant_role_to_ai():
    item = RiwayatItem(role="assistant", content=" Penjelasan singkat ")

    assert item.peran == "ai"
    assert item.konten == "Penjelasan singkat"


def test_riwayat_item_unknown_role_falls_back_to_user():
    item = RiwayatItem(role="moderator", content="cek")

    assert item.peran == "user"


def test_query_request_accepts_history_alias_and_session_alias():
    payload = {
        "question": "  Apa hukum riba menurut Al-Qur'an?  ",
        "topK": 3,
        "history": [
            {"role": "user", "content": "Apa itu riba?"},
            {"role": "assistant", "content": "Riba dilarang."},
        ],
        "sessionTotalChars": 1234,
    }

    req = QueryRequest(**payload)

    assert req.pertanyaan == "Apa hukum riba menurut Al-Qur'an?"
    assert req.top_k == 3
    assert req.session_total_chars == 1234
    assert req.riwayat_percakapan[0].peran == "user"
    assert req.riwayat_percakapan[1].peran == "ai"


def test_query_request_rejects_history_above_limit():
    payload = {
        "pertanyaan": "Jelaskan riba",
        "riwayat_percakapan": [{"peran": "user", "konten": "x"} for _ in range(25)],
    }

    with pytest.raises(ValidationError):
        QueryRequest(**payload)
