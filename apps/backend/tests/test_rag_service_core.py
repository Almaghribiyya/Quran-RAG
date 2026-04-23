import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import Settings
from app.models.schemas import QueryResponse
from app.services import rag_helpers as helpers
from app.services.query_intent import QueryIntent, QueryIntentKind
from app.services.rag_service import RAGService, SessionBudgetExceededError


class _DummyEmbedding:
    async def retrieve(self, *args, **kwargs):
        return []


class _DummyLLM:
    async def rewrite_followup_query(self, *args, **kwargs):
        return ""

    async def refine_search_query(self, *args, **kwargs):
        return ""

    async def generate(self, *args, **kwargs):
        return "dummy"

    async def stream(self, *args, **kwargs):
        if False:
            yield ""


class _Chunk:
    def __init__(self, score: float) -> None:
        self.score = score
        self.nama_surah = "Al-Baqarah"
        self.surah = "Al-Baqarah"
        self.ayat = 275
        self.teks_arab = "..."
        self.terjemahan = "Allah menghalalkan jual beli dan mengharamkan riba."
        self.transliterasi = ""
        self.tafsir_wajiz = "Larangan riba ditegaskan."
        self.tafsir_tahlili = "Penjelasan panjang larangan riba."


def _build_service() -> RAGService:
    settings = Settings()
    return RAGService(_DummyEmbedding(), _DummyLLM(), settings)


def test_ensure_session_budget_raises_when_client_total_exceeds_limit():
    service = _build_service()

    with pytest.raises(SessionBudgetExceededError):
        service.ensure_session_budget(
            pertanyaan="Jelaskan riba",
            riwayat_percakapan=[],
            session_total_chars=service._session_char_budget + 1,
        )


def test_ensure_session_budget_uses_estimation_when_client_total_missing():
    service = _build_service()
    history = [
        type("Item", (), {"konten": "Apa itu riba?"})(),
        type("Item", (), {"konten": "Riba diharamkan."})(),
    ]

    # Tidak melempar error karena estimasi karakter jauh di bawah budget.
    service.ensure_session_budget(
        pertanyaan="Jelaskan lagi",
        riwayat_percakapan=history,
        session_total_chars=0,
    )


def test_get_threshold_identity_is_zero():
    service = _build_service()
    threshold = service._get_threshold("siapa kamu dan apa fungsi sistem ini?")

    assert threshold == 0.0


def test_build_special_response_identity_returns_query_response():
    service = _build_service()
    intent = QueryIntent(
        kind=QueryIntentKind.ASK_SYSTEM_IDENTITY,
        normalized_query="siapa kamu",
        retrieval_query="siapa kamu",
    )

    response = service._build_special_response(intent, "siapa kamu?", [])

    assert isinstance(response, QueryResponse)
    assert response.referensi == []
    assert response.skor_tertinggi == 0.0
    assert "Qur'an RAG" in response.jawaban_llm


@pytest.mark.asyncio
async def test_prepare_generation_returns_no_data_when_chunks_empty(monkeypatch):
    service = _build_service()
    intent = QueryIntent(
        kind=QueryIntentKind.ASK_TEMA,
        normalized_query="apa hukum riba",
        retrieval_query="apa hukum riba",
    )

    async def _fake_retrieve_chunks(*args, **kwargs):
        return [], 0.0, intent

    monkeypatch.setattr(service, "_retrieve_chunks", _fake_retrieve_chunks)

    prepared = await service._prepare_generation("Apa hukum riba?", 3, [])

    assert isinstance(prepared, QueryResponse)
    assert prepared.jawaban_llm == helpers.NO_DATA_MESSAGE
    assert prepared.referensi == []


@pytest.mark.asyncio
async def test_prepare_generation_returns_low_relevance_response(monkeypatch):
    service = _build_service()
    intent = QueryIntent(
        kind=QueryIntentKind.ASK_TEMA,
        normalized_query="apa hukum riba",
        retrieval_query="apa hukum riba",
    )
    chunks = [_Chunk(score=0.01)]

    async def _fake_retrieve_chunks(*args, **kwargs):
        return chunks, 0.01, intent

    monkeypatch.setattr(service, "_retrieve_chunks", _fake_retrieve_chunks)

    prepared = await service._prepare_generation("Apa hukum riba?", 3, [])

    assert isinstance(prepared, QueryResponse)
    assert prepared.jawaban_llm == helpers.LOW_RELEVANCE_MESSAGE
    assert prepared.referensi == []
