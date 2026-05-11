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


def test_align_answer_citations_only_for_explicitly_mentioned_refs():
    intent = QueryIntent(
        kind=QueryIntentKind.ASK_TEMA,
        normalized_query="hukum riba",
        retrieval_query="hukum riba",
    )
    refs = [_build_ref("Ar-Rum", 39), _build_ref("Al-Baqarah", 275)]
    output = RAGService._align_answer_citations("Riba dibahas pada Surah Ar-Rum:39.", refs, intent)
    assert "- Ar-Rum:39" in output
    assert "- Al-Baqarah:275" not in output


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


def test_standalone_jelaskan_query_is_not_followup():
    query = "jelaskan hukum berzina dalam al quran"
    assert not RAGService._looks_like_followup_query(query)
    assert not RAGService._should_use_history_for_query(query)


@pytest.mark.asyncio
async def test_history_aware_query_does_not_stick_to_previous_topic_for_new_question():
    service = build_service()
    intent = classify_query_intent("jelaskan hukum berzina dalam al quran")
    history = [
        RiwayatItem(peran="user", konten="jelaskan hukum riba dalam al quran"),
        RiwayatItem(peran="ai", konten="Rujukan ayat: Ar-Rum:39 dan Ali Imran:130"),
    ]

    rewritten = await service._retrieval._build_history_aware_retrieval_query(intent, history)

    assert rewritten == intent.retrieval_query
    assert "konteks percakapan sebelumnya" not in rewritten
    assert "riba" not in rewritten


def test_semantic_theme_candidates_capture_parent_disobedience():
    intent = QueryIntent(
        kind=QueryIntentKind.ASK_TEMA,
        normalized_query="bagaimana al quran memandang perilaku durhaka kepada orang tua",
        retrieval_query="bagaimana al quran memandang perilaku durhaka kepada orang tua",
    )
    candidates = RetrievalCoordinator._build_semantic_theme_candidates(intent)
    assert any("orang tua" in candidate for candidate in candidates)


def test_session_budget_guard_raises_when_exceeds():
    service = RAGService.__new__(RAGService)
    service._session_char_budget = 100
    service._session_token_budget = 25
    try:
        service.ensure_session_budget("x" * 200, [], session_total_chars=200, session_total_tokens=60)
        assert False
    except SessionBudgetExceededError:
        assert True


def test_get_threshold_identity_is_zero():
    service = RAGService.__new__(RAGService)
    service._threshold = 0.75
    service._specific_reference_threshold = 0.68
    assert service._get_threshold("siapa kamu") == 0.0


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
async def test_prepare_generation_uses_strict_out_of_domain_rejection_before_mid_confidence(monkeypatch):
    service = build_service()
    query = "siapa penemu listrik?"
    intent = classify_query_intent(query)
    chunks = [Chunk(score=0.715)]

    async def _fake_retrieve_chunks(*args, **kwargs):
        return chunks, 0.715, intent

    monkeypatch.setattr(service, "_retrieve_chunks", _fake_retrieve_chunks)
    prepared = await service._prepare_generation(query, 3, [])
    assert isinstance(prepared, QueryResponse)
    assert prepared.referensi == []
    assert "di luar fokus pembahasan" in prepared.jawaban_llm.lower()
    assert prepared.clarification_options == []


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


@pytest.mark.asyncio
async def test_stream_answer_ignores_old_history_for_new_topic_query():
    service = build_service()
    intent = classify_query_intent("jelaskan hukum zina dalam al quran")
    refs = [_build_ref("An-Nur", 2)]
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

    captured = {}

    async def _fake_stream(**kwargs):
        captured["riwayat"] = kwargs.get("riwayat", "")
        yield "Zina dilarang dalam Al-Qur'an."

    service._llm.stream = _fake_stream
    history = [
        RiwayatItem(peran="user", konten="jelaskan hukum riba dalam al quran"),
        RiwayatItem(peran="ai", konten="Riba dilarang dalam Surah Al-Baqarah:275."),
    ]

    events = []
    async for event in service.stream_answer(
        "jelaskan hukum zina dalam al quran",
        top_k=3,
        riwayat_percakapan=history,
    ):
        events.append(event)

    assert captured["riwayat"] == ""
    assert events[-1]["response"]["referensi"] == []


@pytest.mark.asyncio
async def test_stream_answer_keeps_history_for_explicit_followup_query():
    service = build_service()
    intent = classify_query_intent("bagaimana penerapannya?")
    refs = [_build_ref("Al-Baqarah", 275)]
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

    captured = {}

    async def _fake_stream(**kwargs):
        captured["riwayat"] = kwargs.get("riwayat", "")
        yield "Penerapannya adalah menjauhi transaksi ribawi."

    service._llm.stream = _fake_stream
    history = [
        RiwayatItem(peran="user", konten="jelaskan hukum riba dalam al quran"),
        RiwayatItem(peran="ai", konten="Riba dilarang dalam Surah Al-Baqarah:275."),
    ]

    async for _ in service.stream_answer(
        "bagaimana penerapannya?",
        top_k=3,
        riwayat_percakapan=history,
    ):
        pass

    assert "Pengguna: jelaskan hukum riba dalam al quran" in captured["riwayat"]


def test_select_answer_aligned_references_keeps_only_cited_thematic_refs():
    intent = QueryIntent(kind=QueryIntentKind.ASK_TEMA, normalized_query="riba", retrieval_query="riba")
    refs = [_build_ref("Al-Baqarah", 275), _build_ref("Ar-Rum", 39)]
    selected = select_answer_aligned_references(
        "Larangan riba tampak pada Surah Ar-Rum:39.",
        refs,
        intent,
    )
    assert len(selected) == 1
    assert selected[0].surah == "Ar-Rum"


def test_select_answer_aligned_references_sorted_by_similarity():
    intent = QueryIntent(kind=QueryIntentKind.ASK_TEMA, normalized_query="riba", retrieval_query="riba")
    refs = [_build_ref("Ar-Rum", 39, skor=0.71), _build_ref("Al-Baqarah", 275, skor=0.94)]
    selected = select_answer_aligned_references(
        "Larangan riba pada Surah Ar-Rum:39 dan Al-Baqarah:275.",
        refs,
        intent,
    )
    assert len(selected) == 2
    assert selected[0].surah == "Al-Baqarah"


def test_align_answer_citations_no_footer_when_no_explicit_citation():
    intent = QueryIntent(kind=QueryIntentKind.ASK_TEMA, normalized_query="riba", retrieval_query="riba")
    refs = [_build_ref("Ar-Rum", 39), _build_ref("Al-Baqarah", 275)]
    answer = "Al-Qur'an melarang riba dan menegaskan keadilan muamalah."
    aligned = align_answer_citations(answer, refs, intent)
    assert aligned == answer


def test_remove_unsupported_reference_mentions_cleans_surah_colon_pattern():
    text = "Larangan ini disebut pada Surah Ali Imran:130 dan Ar-Rum:39."
    cleaned = remove_unsupported_reference_mentions(text, {"ali imran:130", "ar rum:39"})
    assert "Ali Imran:130" not in cleaned
    assert "Ar-Rum:39" not in cleaned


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


def test_intent_ayat_spesifik_detected():
    intent = classify_query_intent("Jelaskan Surah Ar-Rum ayat 39")
    assert intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK
    assert intent.explicit_surah == "Ar-Rum"
    assert intent.explicit_ayat == 39


def test_intent_tafsir_surah_detected():
    intent = classify_query_intent("Jelaskan tafsir ringkas surah Al-Ikhlas")
    assert intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH
    assert intent.explicit_surah == "Al-Ikhlas"


def test_intent_metadata_detected():
    intent = classify_query_intent("Surah Al-Mulk nomor berapa dan jumlah ayatnya?")
    assert intent.kind == QueryIntentKind.ASK_QURAN_METADATA
    assert intent.explicit_surah == "Al-Mulk"


def test_autocorrect_keeps_core_typo_fix():
    corrected = autocorrect_query_text("berikan penjasan ttg alquran")
    assert corrected == "berikan penjelasan tentang al quran"


def test_autocorrect_does_not_force_non_domain_query_into_quran_terms():
    corrected = autocorrect_query_text("cara membuat nasi goreng")
    assert corrected == "cara membuat nasi goreng"
    assert not has_quran_domain_signal("cara membuat nasi goreng")


def test_intent_does_not_misclassify_nasi_goreng_as_surah_nas():
    intent = classify_query_intent("cara membuat nasi goreng")
    assert intent.explicit_surah is None
    assert intent.kind == QueryIntentKind.ASK_TEMA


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


def test_sensitive_refusal_query_detected():
    assert is_sensitive_refusal_query("hukum menjadi teroris muslim")
    assert is_sensitive_refusal_query("hukum melakukan pengemboman terhadap orang tua")


def test_sensitive_refusal_special_response_zero_reference():
    service = build_service()
    query = "bagaimana pandangan al qur'an terkait berkurban menggunakan uang haram"
    intent = classify_query_intent(query)
    response = service._build_special_response(intent, query, [])
    assert response is not None
    assert response.referensi == []
    assert "tidak dapat membantu" in response.jawaban_llm.lower()


@pytest.mark.asyncio
async def test_stream_answer_out_of_domain_rejection_is_consistent_between_tokens_and_complete():
    service = build_service()
    events = []
    async for event in service.stream_answer(
        "bagaimana cara mengganti ban dalam mobil",
        top_k=3,
        riwayat_percakapan=[],
    ):
        events.append(event)

    token_text = "".join(event.get("content", "") for event in events if event["type"] == "token").strip()
    final_response = events[-1]["response"]

    assert final_response["referensi"] == []
    assert final_response["clarification_options"] == []
    assert "di luar fokus pembahasan" in final_response["jawaban_llm"].lower()
    assert token_text == final_response["jawaban_llm"]


def test_context_dependent_followup_without_history_needs_clarification():
    service = build_service()
    query = "jelaskan lagi maksud ayat tersebut"
    intent = classify_query_intent(query)
    response = service._build_special_response(intent, query, [])
    assert response is not None
    assert response.referensi == []
    assert "membutuhkan konteks yang lebih spesifik" in response.jawaban_llm.lower()
