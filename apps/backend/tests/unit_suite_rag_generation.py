from unittest.mock import AsyncMock

import pytest

from unit_suite_support import Chunk, build_service
from app.models.schemas import QueryResponse
from app.services import rag_helpers as helpers
from app.services.query_intent import QueryIntent, QueryIntentKind


@pytest.mark.asyncio
async def test_prepare_generation_returns_no_data_when_chunks_empty(monkeypatch):
    service = build_service()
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
async def test_prepare_generation_returns_specific_no_data_for_explicit_ayat(monkeypatch):
    service = build_service()
    intent = QueryIntent(
        kind=QueryIntentKind.ASK_AYAT_SPESIFIK,
        normalized_query="surah al ala ayat 40",
        retrieval_query="surah al ala ayat 40",
        explicit_surah="Al-Ala",
        explicit_surahs=["Al-Ala"],
        explicit_ayat=40,
    )

    async def _fake_retrieve_chunks(*args, **kwargs):
        return [], 0.0, intent

    monkeypatch.setattr(service, "_retrieve_chunks", _fake_retrieve_chunks)

    prepared = await service._prepare_generation("surah al-a'la ayat 40", 3, [])

    assert isinstance(prepared, QueryResponse)
    assert "Surah Al-Ala ayat 40" in prepared.jawaban_llm
    assert prepared.referensi == []


@pytest.mark.asyncio
async def test_prepare_generation_returns_low_relevance_response(monkeypatch):
    service = build_service()
    intent = QueryIntent(
        kind=QueryIntentKind.ASK_TEMA,
        normalized_query="apa hukum riba",
        retrieval_query="apa hukum riba",
    )
    chunks = [Chunk(score=0.01)]

    async def _fake_retrieve_chunks(*args, **kwargs):
        return chunks, 0.01, intent

    monkeypatch.setattr(service, "_retrieve_chunks", _fake_retrieve_chunks)

    prepared = await service._prepare_generation("Apa hukum riba?", 3, [])

    assert isinstance(prepared, QueryResponse)
    assert "belum menemukan rujukan ayat" in prepared.jawaban_llm
    assert "skor retrieval" not in prepared.jawaban_llm
    assert prepared.referensi == []
    assert prepared.clarification_options
    assert prepared.pesan_moral_grounded == ""


@pytest.mark.asyncio
async def test_prepare_generation_returns_mid_confidence_response_for_borderline_score(monkeypatch):
    service = build_service()
    intent = QueryIntent(
        kind=QueryIntentKind.ASK_TEMA,
        normalized_query="apa hukum riba",
        retrieval_query="apa hukum riba",
    )
    chunks = [Chunk(score=0.70)]

    async def _fake_retrieve_chunks(*args, **kwargs):
        return chunks, 0.70, intent

    monkeypatch.setattr(service, "_retrieve_chunks", _fake_retrieve_chunks)

    prepared = await service._prepare_generation("Apa hukum riba?", 3, [])

    assert isinstance(prepared, QueryResponse)
    assert "tingkat relevansinya belum cukup kuat" in prepared.jawaban_llm
    assert prepared.referensi
    assert prepared.follow_up
    assert prepared.clarification_options
    assert prepared.pesan_moral_grounded


@pytest.mark.asyncio
async def test_prepare_generation_keeps_rejection_for_non_mid_confidence_intent(monkeypatch):
    service = build_service()
    intent = QueryIntent(
        kind=QueryIntentKind.ASK_QURAN_METADATA,
        normalized_query="sebutkan juz ayat tentang riba",
        retrieval_query="sebutkan juz ayat tentang riba",
        requested_metadata_fields=["juz"],
    )
    chunks = [Chunk(score=0.82)]

    async def _fake_retrieve_chunks(*args, **kwargs):
        return chunks, 0.82, intent

    monkeypatch.setattr(service, "_retrieve_chunks", _fake_retrieve_chunks)

    prepared = await service._prepare_generation(
        "sebutkan juz ayat tentang riba",
        3,
        [],
    )

    assert isinstance(prepared, QueryResponse)
    assert "metadata juz" in prepared.jawaban_llm.lower() or "juz" in prepared.jawaban_llm.lower()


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

    assert [event["type"] for event in events] == ["referensi", "token", "token", "token", "token", "complete"]
    assert events[0]["referensi"] == []
    assert events[-1]["response"]["jawaban_llm"] == "Qur'an RAG adalah asisten."


@pytest.mark.asyncio
async def test_prepare_generation_returns_special_greeting_without_references():
    service = build_service()

    prepared = await service._prepare_generation("halo", 3, [])

    assert isinstance(prepared, QueryResponse)
    assert prepared.referensi == []
    assert prepared.skor_tertinggi == 0.0
    assert "Halo" in prepared.jawaban_llm
