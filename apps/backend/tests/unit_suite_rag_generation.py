from unittest.mock import AsyncMock

import pytest

from unit_suite_support import Chunk, build_service
from app.models.schemas import QueryResponse
from app.models.schemas import ReferensiItem
from app.services import rag_helpers as helpers
from app.services.query_intent import QueryIntent, QueryIntentKind
from app.services.rag_service import _PreparedResponse


def _build_ref(surah: str, ayat: int):
    return ReferensiItem(
        skor_kemiripan=0.9,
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
async def test_prepare_generation_returns_mid_confidence_response(monkeypatch):
    service = build_service()
    intent = QueryIntent(kind=QueryIntentKind.ASK_TEMA, normalized_query="riba", retrieval_query="riba")
    chunks = [Chunk(score=0.70)]

    async def _fake_retrieve_chunks(*args, **kwargs):
        return chunks, 0.70, intent

    monkeypatch.setattr(service, "_retrieve_chunks", _fake_retrieve_chunks)
    prepared = await service._prepare_generation("Apa hukum riba?", 3, [])
    assert isinstance(prepared, QueryResponse)
    assert "tingkat relevansinya belum cukup kuat" in prepared.jawaban_llm
    assert prepared.referensi == []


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
async def test_prepare_generation_returns_special_greeting_without_references():
    service = build_service()
    prepared = await service._prepare_generation("halo", 3, [])
    assert isinstance(prepared, QueryResponse)
    assert prepared.referensi == []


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


@pytest.mark.asyncio
async def test_stream_answer_sensitive_refusal_returns_no_references():
    service = build_service()
    events = []
    async for event in service.stream_answer(
        "hukum menjadi teroris muslim",
        top_k=3,
        riwayat_percakapan=[],
    ):
        events.append(event)
    final_response = events[-1]["response"]
    assert final_response["referensi"] == []
    assert "tidak dapat membantu" in final_response["jawaban_llm"].lower()
