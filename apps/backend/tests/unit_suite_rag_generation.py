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
    assert "belum cukup kuat" in prepared.jawaban_llm
    assert "skor retrieval" in prepared.jawaban_llm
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
    chunks = [Chunk(score=0.76)]

    async def _fake_retrieve_chunks(*args, **kwargs):
        return chunks, 0.76, intent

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
    assert "belum cukup kuat" in prepared.jawaban_llm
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

    assert [event["type"] for event in events] == ["referensi", "token", "token", "token", "token", "complete"]
    assert events[0]["referensi"] == []
    assert events[-1]["response"]["jawaban_llm"] == "Qur'an RAG adalah asisten."
