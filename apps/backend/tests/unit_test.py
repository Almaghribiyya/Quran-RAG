import sys
import json
import base64
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import Settings
from app.models.schemas import QueryRequest, QueryResponse, RiwayatItem
from app.services import rag_helpers as helpers
from app.services.query_intent import (
    QueryIntent,
    QueryIntentKind,
    classify_query_intent,
)
from app.services.rag_service import RAGService, SessionBudgetExceededError
from app.routers import ask as ask_router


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

    async def rewrite_answer_style(self, *args, **kwargs):
        return kwargs.get("core_answer", "dummy")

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
    }

    req = QueryRequest(**payload)

    assert req.pertanyaan == "Apa hukum riba menurut Al-Qur'an?"
    assert req.top_k == 3
    assert req.session_total_chars == 1234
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


def test_sanitize_llm_output_removes_internal_prompt_markers():
    cleaned = RAGService._sanitize_llm_output(
        "Jawaban ada di <user_context> dan <conversation_history>."
    )

    assert "<conversation_history>" not in cleaned
    assert "<user_context>" not in cleaned
    assert "conversation_history" not in cleaned.lower()
    assert "user_context" not in cleaned.lower()


def test_align_answer_citations_keeps_only_references_mentioned_in_body():
    intent = QueryIntent(
        kind=QueryIntentKind.ASK_TEMA,
        normalized_query="hukum riba menurut al quran",
        retrieval_query="hukum riba menurut al quran",
    )
    referensi = [
        type("Ref", (), {"surah": "Ar-Rum", "ayat": 39})(),
        type("Ref", (), {"surah": "Ar-Rum", "ayat": 38})(),
        type("Ref", (), {"surah": "Al-Baqarah", "ayat": 275})(),
    ]

    cleaned = RAGService._align_answer_citations(
        "Riba diterangkan antara lain pada Surah Ar-Rum:39.",
        referensi,
        intent,
    )

    assert "- Ar-Rum:39" in cleaned
    assert "- Ar-Rum:38" not in cleaned
    assert "- Al-Baqarah:275" not in cleaned


def test_followup_detection_and_history_usage():
    assert RAGService._looks_like_followup_query("jelaskan lagi maksud ayat tersebut")
    assert not RAGService._looks_like_followup_query("apa itu riba")
    assert RAGService._should_use_history_for_query("bagaimana penerapannya di kehidupan sekarang")
    assert not RAGService._should_use_history_for_query("hukum riba menurut al quran")
    assert not RAGService._should_use_history_for_query("hukum rokok")


def test_build_recent_history_window_keeps_relevant_turns():
    history = [
        type("Item", (), {"peran": "user", "konten": "Apa hukum riba?"})(),
        type("Item", (), {"peran": "ai", "konten": "Riba dilarang, rujukan Al-Baqarah:275."})(),
        type("Item", (), {"peran": "user", "konten": "Bagaimana penerapannya di era modern?"})(),
    ]

    window = helpers.build_recent_history_window(
        history,
        max_items=6,
        max_item_chars=120,
        max_total_chars=700,
    )

    assert "Apa hukum riba?" in window
    assert "Bagaimana penerapannya di era modern?" in window


@pytest.mark.asyncio
async def test_history_aware_retrieval_query_uses_followup_history():
    rag = RAGService.__new__(RAGService)
    rag._followup_history_turn_limit = 8
    rag._followup_history_item_chars = 320
    rag._followup_history_total_chars = 2800
    rag._llm = type("LLMStub", (), {})()
    rag._llm.rewrite_followup_query = AsyncMock(
        return_value="penerapan larangan riba pada praktik modern"
    )

    intent = QueryIntent(
        kind=QueryIntentKind.ASK_TEMA,
        normalized_query="bagaimana penerapannya di kehidupan sekarang",
        retrieval_query="bagaimana penerapannya di kehidupan sekarang",
    )
    history = [
        type("Item", (), {"peran": "user", "konten": "Apa hukum riba menurut Al-Qur'an?"})(),
        type("Item", (), {"peran": "ai", "konten": "Riba dilarang, rujukan utama Al-Baqarah:275."})(),
    ]

    rewritten = await rag._build_history_aware_retrieval_query(intent, history)

    assert rewritten == "penerapan larangan riba pada praktik modern"
    rag._llm.rewrite_followup_query.assert_awaited_once()
    kwargs = rag._llm.rewrite_followup_query.await_args.kwargs
    assert kwargs["query"] == "bagaimana penerapannya di kehidupan sekarang"
    assert kwargs["max_history_chars"] == 2800
    assert "Pengguna:" in kwargs["conversation_history"]
    assert "Asisten:" in kwargs["conversation_history"]


@pytest.mark.asyncio
async def test_history_aware_retrieval_query_passes_followup_budget_to_rewrite():
    rag = RAGService.__new__(RAGService)
    rag._followup_history_turn_limit = 8
    rag._followup_history_item_chars = 320
    rag._followup_history_total_chars = 2800
    rag._llm = type("LLMStub", (), {})()
    rag._llm.rewrite_followup_query = AsyncMock(return_value="penerapan riba modern")

    intent = QueryIntent(
        kind=QueryIntentKind.ASK_TEMA,
        normalized_query="bagaimana penerapannya sekarang",
        retrieval_query="bagaimana penerapannya sekarang",
    )
    history = [
        type("Item", (), {"peran": "user", "konten": "Apa hukum riba menurut Al-Qur'an?"})(),
        type("Item", (), {"peran": "ai", "konten": "Riba dilarang, rujukan utama Al-Baqarah:275."})(),
    ]

    await rag._build_history_aware_retrieval_query(intent, history)
    kwargs = rag._llm.rewrite_followup_query.await_args.kwargs

    assert kwargs["max_history_chars"] == 2800
    assert "Pengguna:" in kwargs["conversation_history"]
    assert "Asisten:" in kwargs["conversation_history"]


@pytest.mark.asyncio
async def test_history_aware_retrieval_query_falls_back_to_anchor_when_rewrite_same_as_base():
    rag = RAGService.__new__(RAGService)
    rag._followup_history_turn_limit = 8
    rag._followup_history_item_chars = 320
    rag._followup_history_total_chars = 2800
    rag._llm = type("LLMStub", (), {})()
    rag._llm.rewrite_followup_query = AsyncMock(return_value="iya")

    intent = QueryIntent(
        kind=QueryIntentKind.ASK_TEMA,
        normalized_query="iya",
        retrieval_query="iya",
    )
    history = [
        type("Item", (), {"peran": "user", "konten": "Apa hukum riba?"})(),
        type("Item", (), {"peran": "ai", "konten": "Riba dilarang, rujukan utama Al-Baqarah:275."})(),
    ]

    rewritten = await rag._build_history_aware_retrieval_query(intent, history)

    assert "konteks percakapan sebelumnya" in rewritten
    assert "Apa hukum riba?" in rewritten


@pytest.mark.asyncio
async def test_history_aware_retrieval_query_skips_rewrite_for_explicit_reference():
    rag = RAGService.__new__(RAGService)
    rag._followup_history_turn_limit = 8
    rag._followup_history_item_chars = 320
    rag._followup_history_total_chars = 2800
    rag._llm = type("LLMStub", (), {})()
    rag._llm.rewrite_followup_query = AsyncMock(return_value="unused")

    intent = QueryIntent(
        kind=QueryIntentKind.ASK_AYAT_SPESIFIK,
        normalized_query="tafsir al-baqarah ayat 275",
        retrieval_query="tafsir al-baqarah ayat 275",
        explicit_surah="Al-Baqarah",
        explicit_surahs=["Al-Baqarah"],
        explicit_ayat=275,
    )
    history = [
        type("Item", (), {"peran": "user", "konten": "Apa hukum riba?"})(),
        type("Item", (), {"peran": "ai", "konten": "Riba dilarang."})(),
    ]

    rewritten = await rag._build_history_aware_retrieval_query(intent, history)

    assert rewritten == "tafsir al-baqarah ayat 275"
    rag._llm.rewrite_followup_query.assert_not_awaited()


def test_followup_prioritizes_references_from_history():
    rag = RAGService.__new__(RAGService)
    intent = QueryIntent(
        kind=QueryIntentKind.ASK_TEMA,
        normalized_query="jelaskan lagi maksud ayat tersebut",
        retrieval_query="jelaskan lagi maksud ayat tersebut",
    )
    chunks = [
        type("Chunk", (), {"nama_surah": "Al-Baqarah", "ayat": 278, "score": 0.91})(),
        type("Chunk", (), {"nama_surah": "Ali Imran", "ayat": 130, "score": 0.88})(),
        type("Chunk", (), {"nama_surah": "Al-Baqarah", "ayat": 279, "score": 0.86})(),
    ]
    history = [
        type("Item", (), {"peran": "ai", "konten": "Rujukan utama: Ali Imran:130 dan Al-Baqarah:279."})(),
    ]

    filtered = rag._prioritize_history_references_for_followup(chunks, intent, history)

    assert [f"{chunk.nama_surah}:{chunk.ayat}" for chunk in filtered] == [
        "Ali Imran:130",
        "Al-Baqarah:279",
    ]


def test_classify_query_intent_preserves_critical_routes():
    multi_surah = classify_query_intent(
        "jelaskan ringkas tema riba pada surah ar-rum dan al-baqarah"
    )
    metadata = classify_query_intent(
        "sebutkan juz dan halaman untuk ayat tentang riba"
    )

    assert multi_surah.kind == QueryIntentKind.ASK_TAFSIR_SURAH
    assert len(multi_surah.explicit_surahs) >= 2
    assert metadata.kind == QueryIntentKind.ASK_QURAN_METADATA


def test_classify_query_intent_identity_and_summary_routes():
    identity = classify_query_intent("siapa kamu dan fitur apa yang bisa kamu bantu")
    summary = classify_query_intent("tolong ringkas percakapan ini")

    assert identity.kind == QueryIntentKind.ASK_SYSTEM_IDENTITY
    assert summary.kind == QueryIntentKind.ASK_CONVERSATION_SUMMARY


def test_alias_metadata_answer_stays_honest_when_data_absent():
    intent = QueryIntent(
        kind=QueryIntentKind.ASK_SURAH_METADATA,
        normalized_query="apa nama lain surah at taubah",
        retrieval_query="apa nama lain surah at taubah",
        explicit_surah="At-Taubah",
        explicit_surahs=["At-Taubah"],
    )

    answer = RAGService._build_surah_alias_metadata_answer(
        intent,
        "apa nama lain surah at taubah",
    )

    assert "belum menemukan metadata alias resmi" in answer.lower()
    assert "al-bara" not in answer.lower()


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
    assert response.clarification_options == []
    assert response.pesan_moral_grounded == ""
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
    assert "belum cukup kuat" in prepared.jawaban_llm
    assert "skor retrieval" in prepared.jawaban_llm
    assert prepared.referensi == []
    assert prepared.clarification_options
    assert prepared.pesan_moral_grounded == ""


@pytest.mark.asyncio
async def test_prepare_generation_returns_mid_confidence_response_for_borderline_score(monkeypatch):
    service = _build_service()
    intent = QueryIntent(
        kind=QueryIntentKind.ASK_TEMA,
        normalized_query="apa hukum riba",
        retrieval_query="apa hukum riba",
    )
    chunks = [_Chunk(score=0.76)]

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
    service = _build_service()
    intent = QueryIntent(
        kind=QueryIntentKind.ASK_QURAN_METADATA,
        normalized_query="sebutkan juz ayat tentang riba",
        retrieval_query="sebutkan juz ayat tentang riba",
        requested_metadata_fields=["juz"],
    )
    chunks = [_Chunk(score=0.82)]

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


def test_needs_retrieval_escalation_for_borderline_score():
    service = _build_service()
    intent = QueryIntent(
        kind=QueryIntentKind.ASK_TEMA,
        normalized_query="hukum riba",
        retrieval_query="hukum riba",
    )
    threshold = service._get_threshold("apa hukum riba")

    assert service._needs_retrieval_escalation(
        intent=intent,
        top_score=threshold - 0.01,
        threshold=threshold,
    )


def test_build_context_reorders_chunks_for_lost_middle():
    limits = helpers.ContextLimits(
        max_arabic_chars=100,
        max_transliteration_chars=100,
        max_terjemahan_chars=200,
        max_tafsir_wajiz_chars=200,
        max_tafsir_tahlili_chars=200,
        max_tafsir_tahlili_compact_chars=120,
        max_context_total_chars=5000,
    )
    chunks = [
        type("Chunk", (), {
            "nama_surah": "Al-Baqarah",
            "ayat": 275,
            "teks_arab": "...",
            "transliterasi": "...",
            "terjemahan": "Larangan riba disebut tegas.",
            "tafsir_wajiz": "Riba diharamkan.",
            "tafsir_tahlili": "Penjelasan tentang larangan riba.",
        })(),
        type("Chunk", (), {
            "nama_surah": "Ar-Rum",
            "ayat": 39,
            "teks_arab": "...",
            "transliterasi": "...",
            "terjemahan": "Tambahan riba tidak menambah nilai di sisi Allah.",
            "tafsir_wajiz": "Peringatan terhadap praktik riba.",
            "tafsir_tahlili": "Penekanan etika muamalah.",
        })(),
        type("Chunk", (), {
            "nama_surah": "Ali Imran",
            "ayat": 130,
            "teks_arab": "...",
            "transliterasi": "...",
            "terjemahan": "Larangan memakan riba berlipat ganda.",
            "tafsir_wajiz": "Larangan riba berat.",
            "tafsir_tahlili": "Ajakan bertakwa dalam transaksi.",
        })(),
    ]

    context = helpers.build_context(
        chunks,
        limits,
        query_text="hukum riba",
        enable_extractive_compression=True,
        evidence_sentences_per_field=1,
        reorder_for_lost_middle=True,
    )

    first = context.find("Surah Al-Baqarah:275")
    middle = context.find("Surah Ali Imran:130")
    last = context.find("Surah Ar-Rum:39")
    assert first != -1 and middle != -1 and last != -1
    assert first < middle < last


@pytest.mark.asyncio
async def test_stream_answer_special_response_keeps_sse_contract():
    service = _build_service()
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


def _build_fake_bearer(sub: str) -> str:
    header = base64.urlsafe_b64encode(json.dumps({"alg": "none"}).encode()).decode().rstrip("=")
    payload = base64.urlsafe_b64encode(json.dumps({"sub": sub}).encode()).decode().rstrip("=")
    return f"Bearer {header}.{payload}.signature"


def test_extract_uid_from_auth_header_reads_sub_claim():
    token = _build_fake_bearer("user-123")
    uid = ask_router._extract_uid_from_auth_header(token)

    assert uid == "user-123"


def test_resolve_profile_limit_distinguishes_eval_and_chat():
    req_eval = type("Req", (), {"headers": {ask_router.settings.rate_limit_profile_header: "eval"}})()
    req_chat = type("Req", (), {"headers": {ask_router.settings.rate_limit_profile_header: "chat"}})()

    assert ask_router._resolve_profile_limit(req_eval) == ask_router.settings.rate_limit_eval_per_user
    assert ask_router._resolve_profile_limit(req_chat) == ask_router.settings.rate_limit_chat_per_user
