import base64
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import Settings
from app.models.schemas import QueryRequest, QueryResponse, ReferensiItem, RiwayatItem
from app.routers import ask as ask_router
from app.services import rag_helpers as helpers
from app.services.query_intent import (
    QueryIntent,
    QueryIntentKind,
    autocorrect_query_text,
    classify_query_intent,
    has_quran_domain_signal,
    is_greeting_query,
    is_strong_out_of_domain_query,
    is_sensitive_refusal_query,
)
from app.services.rag_references import (
    align_answer_citations,
    remove_unsupported_reference_mentions,
    select_answer_aligned_references,
)
from app.services.rag_retrieval import RetrievalCoordinator
from app.services.rag_service import (
    RAGService,
    SessionBudgetExceededError,
    _PreparedResponse,
)


class DummyEmbedding:
    async def retrieve(self, *args, **kwargs):
        return []


class DummyLLM:
    async def rewrite_followup_query(self, *args, **kwargs):
        return ""

    async def refine_search_query(self, *args, **kwargs):
        return ""

    async def generate(self, *args, **kwargs):
        return "dummy"

    async def rewrite_answer_style(self, *args, **kwargs):
        return kwargs.get("core_answer", "dummy")

    async def stream(self, *args, **kwargs):
        if False:
            yield ""


class Chunk:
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


def build_service() -> RAGService:
    settings = Settings()
    return RAGService(DummyEmbedding(), DummyLLM(), settings)


def _build_ref(surah: str, ayat: int, skor: float = 0.9) -> ReferensiItem:
    return ReferensiItem(
        skor_kemiripan=skor,
        surah=surah,
        nomor_surah=0,
        ayat=ayat,
        juz=0,
        halaman=0,
        teks_arab="...",
        terjemahan="...",
        transliterasi="",
        tafsir_wajiz="...",
        tafsir_tahlili="...",
    )


def test_sanitize_llm_output_removes_internal_markers():
    cleaned = RAGService._sanitize_llm_output("Jawaban ada di <user_context> dan <conversation_history>.")
    assert "user_context" not in cleaned.lower()
    assert "conversation_history" not in cleaned.lower()





def test_build_referensi_uses_dense_score_for_display():
    chunk = type(
        "DocChunk",
        (),
        {
            "score": 0.98,
            "dense_score": 0.73456,
            "surah": 2,
            "nama_surah": "Al-Baqarah",
            "ayat": 275,
            "juz": 3,
            "halaman": 47,
            "teks_arab": "...",
            "transliterasi": "...",
            "terjemahan": "...",
            "tafsir_wajiz": "...",
            "tafsir_tahlili": "...",
            "kategori_surah": "Madaniyyah",
            "arti_surah": "Sapi Betina",
            "catatan_kaki": "",
        },
    )()
    refs = helpers.build_referensi([chunk])
    assert refs[0].skor_kemiripan == 0.7346


def test_followup_detection_and_history_usage_basic():
    assert RAGService._looks_like_followup_query("jelaskan lagi maksud ayat tersebut")
    assert RAGService._should_use_history_for_query("bagaimana penerapannya di kehidupan sekarang")
    assert not RAGService._should_use_history_for_query("hukum riba menurut al quran")


def test_greeting_query_detected():
    assert is_greeting_query("assalamualaikum")


@pytest.mark.asyncio
async def test_prepare_generation_returns_no_data_when_chunks_empty(monkeypatch):
    service = build_service()
    intent = QueryIntent(kind=QueryIntentKind.ASK_TEMA, normalized_query="riba", retrieval_query="riba")

    async def _fake_retrieve_chunks(*args, **kwargs):
        return [], 0.0, intent

    monkeypatch.setattr(service, "_retrieve_chunks", _fake_retrieve_chunks)
    prepared = await service._prepare_generation("Apa hukum riba?", 3, [])
    assert isinstance(prepared, QueryResponse)
    assert prepared.jawaban_llm == helpers.NO_DATA_MESSAGE

@pytest.mark.asyncio
async def test_stream_answer_special_response_keeps_sse_contract():
    service = build_service()
    special = QueryResponse(
        status="success",
        pertanyaan="siapa kamu",
        jawaban_llm="Qur'an RAG adalah asisten.",
        referensi=[],
        follow_up="",
        skor_tertinggi=0.0,
    )
    service._prepare_generation = AsyncMock(return_value=special)
    events = []
    async for event in service.stream_answer("siapa kamu", top_k=3, riwayat_percakapan=[]):
        events.append(event)
    assert [event["type"] for event in events][:2] == ["referensi", "token"]
    assert events[-1]["type"] == "complete"


@pytest.mark.asyncio
async def test_stream_answer_keeps_only_mentioned_references_in_final_card():
    service = build_service()
    intent = QueryIntent(kind=QueryIntentKind.ASK_TEMA, normalized_query="riba", retrieval_query="riba")
    refs = [_build_ref("Ar-Rum", 39), _build_ref("Al-Baqarah", 275)]
    prepared = _PreparedResponse(
        intent=intent,
        chunks=[],
        referensi_all=refs,
        referensi_user=refs,
        skor=0.88,
        threshold=0.75,
        answer_mode="tematik",
    )
    service._prepare_generation = AsyncMock(return_value=prepared)

    async def _fake_stream(**kwargs):
        yield "Larangan riba dijelaskan pada Surah Ar-Rum:39."

    service._llm.stream = _fake_stream
    events = []
    async for event in service.stream_answer("riba", top_k=3, riwayat_percakapan=[]):
        events.append(event)
    final_response = events[-1]["response"]
    assert len(final_response["referensi"]) == 1
    assert final_response["referensi"][0]["surah"] == "Ar-Rum"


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


def test_extract_uid_from_auth_header_reads_sub_claim():
    header = base64.urlsafe_b64encode(json.dumps({"alg": "none"}).encode()).decode().rstrip("=")
    payload = base64.urlsafe_b64encode(json.dumps({"sub": "user-123"}).encode()).decode().rstrip("=")
    token = f"Bearer {header}.{payload}.signature"
    uid = ask_router._extract_uid_from_auth_header(token)
    assert uid == "user-123"


def test_intent_ayat_spesifik_detected():
    intent = classify_query_intent("Jelaskan Surah Ar-Rum ayat 39")
    assert intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK
    assert intent.explicit_surah == "Ar-Rum"
    assert intent.explicit_ayat == 39


def test_general_practical_query_detected_as_out_of_domain():
    assert is_strong_out_of_domain_query("bagaimana cara mengganti ban dalam mobil")
    assert is_strong_out_of_domain_query("bagaimana cara membuat seblak atau mencuci motor")


def test_special_response_for_help_is_reference_free():
    service = build_service()
    intent = classify_query_intent("bantu saya")
    response = service._build_special_response(intent, "bantu saya", [])
    assert response is not None
    assert response.referensi == []
    assert "Contoh pertanyaan" in response.jawaban_llm

def test_context_dependent_followup_without_history_needs_clarification():
    service = build_service()
    query = "jelaskan lagi maksud ayat tersebut"
    intent = classify_query_intent(query)
    response = service._build_special_response(intent, query, [])
    assert response is not None
    assert response.referensi == []
    assert "membutuhkan konteks yang lebih spesifik" in response.jawaban_llm.lower()
