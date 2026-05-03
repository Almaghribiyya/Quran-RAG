from unittest.mock import AsyncMock

import pytest

from unit_suite_support import build_service
from app.models.schemas import QueryResponse, ReferensiItem
from app.services import rag_helpers as helpers
from app.services.query_intent import (
    QueryIntent,
    QueryIntentKind,
    classify_query_intent,
    is_greeting_query,
)
from app.services.rag_retrieval import RetrievalConfig, RetrievalCoordinator
from app.services.rag_service import RAGService, SessionBudgetExceededError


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


def test_build_referensi_uses_dense_similarity_for_display_score():
    chunks = [
        type(
            "Chunk",
            (),
            {
                "score": 0.9988,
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
    ]

    refs = helpers.build_referensi(chunks)

    assert len(refs) == 1
    assert refs[0].skor_kemiripan == 0.7346


def test_followup_detection_and_history_usage():
    assert RAGService._looks_like_followup_query("jelaskan lagi maksud ayat tersebut")
    assert RAGService._looks_like_followup_query("ya, bahas lebih jauh")
    assert RAGService._looks_like_followup_query("ya, saya ingin mendalami lebih lanjut")
    assert not RAGService._looks_like_followup_query("apa itu riba")
    assert RAGService._should_use_history_for_query("bagaimana penerapannya di kehidupan sekarang")
    assert RAGService._should_use_history_for_query("ya, bahas lebih jauh")
    assert not RAGService._should_use_history_for_query("hukum riba menurut al quran")
    assert not RAGService._should_use_history_for_query("hukum rokok")


def test_select_user_references_keeps_card_for_followup_thematic_query():
    intent = QueryIntent(
        kind=QueryIntentKind.ASK_TEMA,
        normalized_query="ya bahas lebih jauh",
        retrieval_query="ya bahas lebih jauh",
    )
    refs = [
        ReferensiItem(
            skor_kemiripan=0.91,
            surah="Al-Ahzab",
            ayat=31,
            juz=22,
            halaman=422,
            teks_arab="...",
            terjemahan="...",
            transliterasi="...",
            tafsir_wajiz="...",
            tafsir_tahlili="...",
        )
    ]

    selected = helpers.select_user_references(intent, "ya, bahas lebih jauh", refs)

    assert len(selected) == 1
    assert selected[0].surah == "Al-Ahzab"
    assert selected[0].ayat == 31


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


def test_extract_history_topic_keywords_prioritizes_domain_topic():
    history = [
        type("Item", (), {"peran": "user", "konten": "Apa hukum riba menurut Al-Qur'an?"})(),
        type("Item", (), {"peran": "ai", "konten": "Riba dilarang dan terkait keadilan muamalah."})(),
        type("Item", (), {"peran": "user", "konten": "Bagaimana penerapannya sekarang?"})(),
    ]

    keywords = helpers.extract_history_topic_keywords(history, max_items=6, max_keywords=4)

    assert "riba" in keywords


def test_semantic_theme_candidates_capture_women_work_fatigue_query():
    intent = QueryIntent(
        kind=QueryIntentKind.ASK_TEMA,
        normalized_query="tampilkan ayat yang membahas tentang perempuan yang tetap bekerja meskipun sudah lelah",
        retrieval_query="tampilkan ayat yang membahas tentang perempuan yang tetap bekerja meskipun sudah lelah",
    )

    candidates = RetrievalCoordinator._build_semantic_theme_candidates(intent)

    assert candidates
    assert any("perempuan" in candidate or "laki laki" in candidate for candidate in candidates)


def test_semantic_theme_candidates_empty_for_explicit_reference_query():
    intent = QueryIntent(
        kind=QueryIntentKind.ASK_TEMA,
        normalized_query="tafsir an nisa ayat 124 tentang perempuan bekerja",
        retrieval_query="tafsir an nisa ayat 124 tentang perempuan bekerja",
        explicit_surah="An-Nisa",
        explicit_surahs=["An-Nisa"],
        explicit_ayat=124,
    )

    candidates = RetrievalCoordinator._build_semantic_theme_candidates(intent)

    assert candidates == []


def test_implicit_thematic_signal_detected_for_relational_theme_query():
    query = "tampilkan ayat tentang perempuan yang tetap bekerja meskipun sudah lelah"

    assert RetrievalCoordinator._contains_implicit_thematic_signal(query)


def test_implicit_thematic_signal_not_detected_for_direct_reference_query():
    query = "tafsir surah an nisa ayat 124"

    assert not RetrievalCoordinator._contains_implicit_thematic_signal(query)


@pytest.mark.asyncio
async def test_collect_candidate_queries_applies_semantic_bridge_cap_and_rewrite():
    coordinator = RetrievalCoordinator.__new__(RetrievalCoordinator)
    coordinator._cfg = RetrievalConfig(
        enable_ambiguous_query_rewrite=True,
        enable_retrieval_escalation=True,
        enable_semantic_theme_bridge=True,
        semantic_theme_bridge_max_candidates=2,
        retrieval_borderline_margin=0.04,
        retrieval_escalation_hnsw_ef=256,
        retrieval_escalation_exact=False,
        retrieval_quality_min_hits=2,
        retrieval_quality_floor_score=0.60,
        followup_history_turn_limit=8,
        followup_history_item_chars=320,
        followup_history_total_chars=2800,
        followup_rewrite_max_chars=2600,
    )
    coordinator._llm = type("LLMStub", (), {})()
    coordinator._llm.refine_search_query = AsyncMock(return_value="amal perempuan dalam ujian")

    intent = QueryIntent(
        kind=QueryIntentKind.ASK_TEMA,
        normalized_query="tampilkan ayat tentang perempuan yang tetap bekerja meskipun sudah lelah",
        retrieval_query="tampilkan ayat tentang perempuan yang tetap bekerja meskipun sudah lelah",
    )

    candidates = await coordinator._collect_candidate_queries(
        pertanyaan=intent.normalized_query,
        intent=intent,
        retrieval_query=intent.retrieval_query,
        riwayat_percakapan=[],
    )

    assert candidates[0] == intent.retrieval_query
    assert "amal perempuan dalam ujian" in candidates
    # Base query + maksimal 2 semantic bridge + 1 rewrite.
    assert len(candidates) <= 4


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


@pytest.mark.asyncio
async def test_history_aware_retrieval_query_uses_contextual_surah_for_deictic_ayat():
    rag = RAGService.__new__(RAGService)
    rag._followup_history_turn_limit = 8
    rag._followup_history_item_chars = 320
    rag._followup_history_total_chars = 2800
    rag._llm = type("LLMStub", (), {})()
    rag._llm.rewrite_followup_query = AsyncMock(return_value="tafsir surah ini ayat 2")

    intent = QueryIntent(
        kind=QueryIntentKind.ASK_AYAT_SPESIFIK,
        normalized_query="tafsir surah ini ayat 2",
        retrieval_query="tafsir surah ini ayat 2",
        explicit_ayat=2,
    )
    history = [
        type("Item", (), {"peran": "user", "konten": "Jelaskan tafsir Surah Al-Ikhlas."})(),
        type("Item", (), {"peran": "ai", "konten": "Rujukan utama: Al-Ikhlas:1."})(),
    ]

    rewritten = await rag._build_history_aware_retrieval_query(intent, history)

    assert "surah Al-Ikhlas ayat 2" in rewritten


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


def test_greeting_query_is_detected_without_forcing_quran_retrieval():
    assert is_greeting_query("halo")
    assert is_greeting_query("assalamualaikum")
    assert not is_greeting_query("apa hukum riba")


def test_classify_query_intent_detects_al_ala_variants_and_last_ayat_requests():
    ayat_spesifik = classify_query_intent("berikan saya surah al-a'la ayat 1")
    ayat_terakhir = classify_query_intent("Berikan saya tafsir ayat terakhir al-a'la")
    lima_ayat_terakhir = classify_query_intent(
        "coba tafsirkan 5 ayat terakhir dari surah Al-A'la"
    )

    assert ayat_spesifik.kind == QueryIntentKind.ASK_AYAT_SPESIFIK
    assert ayat_spesifik.explicit_surah == "Al-Ala"
    assert ayat_spesifik.explicit_ayat == 1

    assert ayat_terakhir.kind == QueryIntentKind.ASK_AYAT_SPESIFIK
    assert ayat_terakhir.explicit_surah == "Al-Ala"
    assert ayat_terakhir.explicit_ayat == 19

    assert lima_ayat_terakhir.kind == QueryIntentKind.ASK_TAFSIR_SURAH
    assert lima_ayat_terakhir.explicit_surah == "Al-Ala"
    assert lima_ayat_terakhir.explicit_ayat_range == [15, 16, 17, 18, 19]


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


def test_merge_answer_with_metadata_summary_disabled_returns_raw_answer():
    intent = QueryIntent(
        kind=QueryIntentKind.ASK_AYAT_SPESIFIK,
        normalized_query="tafsir al baqarah ayat 275",
        retrieval_query="tafsir al baqarah ayat 275",
        explicit_surah="Al-Baqarah",
        explicit_surahs=["Al-Baqarah"],
        explicit_ayat=275,
    )
    referensi = [
        type(
            "Ref",
            (),
            {
                "surah": "Al-Baqarah",
                "ayat": 275,
                "juz": 3,
                "halaman": 47,
            },
        )(),
    ]

    merged = RAGService._merge_answer_with_metadata_summary(
        "Ayat ini menegaskan perbedaan.",
        intent,
        referensi,
    )

    assert merged == "Ayat ini menegaskan perbedaan."


@pytest.mark.asyncio
async def test_stream_answer_delivers_raw_llm_response():
    service = build_service()
    chunk = type(
        "Chunk",
        (),
        {
            "score": 0.93,
            "nama_surah": "Al-Baqarah",
            "surah": "Al-Baqarah",
            "ayat": 275,
            "juz": 3,
            "halaman": 47,
            "teks_arab": "...",
            "terjemahan": "Allah menghalalkan jual beli dan mengharamkan riba.",
            "transliterasi": "",
            "tafsir_wajiz": "Larangan riba ditegaskan.",
            "tafsir_tahlili": "Penjelasan panjang larangan riba.",
        },
    )()
    intent = QueryIntent(
        kind=QueryIntentKind.ASK_AYAT_SPESIFIK,
        normalized_query="tafsir al baqarah ayat 275",
        retrieval_query="tafsir al baqarah ayat 275",
        explicit_surah="Al-Baqarah",
        explicit_surahs=["Al-Baqarah"],
        explicit_ayat=275,
    )
    referensi = helpers.build_referensi([chunk])
    prepared = type(
        "Prepared",
        (),
        {
            "intent": intent,
            "chunks": [chunk],
            "referensi_all": referensi,
            "referensi_user": referensi,
            "skor": 0.93,
            "threshold": 0.7,
            "answer_mode": "ayat",
        },
    )()

    async def fake_prepare_generation(*args, **kwargs):
        return prepared

    service._prepare_generation = fake_prepare_generation
    async def fake_stream(*args, **kwargs):
        yield "Ayat ini menegaskan bahwa riba tidak disamakan dengan jual beli yang halal."

    service._llm.stream = fake_stream

    events = []
    async for event in service.stream_answer("tafsir al baqarah ayat 275"):
        events.append(event)

    response = events[-1]["response"]
    assert "Metadata rujukan utama:" not in response["jawaban_llm"]
    assert "Ayat ini menegaskan bahwa riba tidak disamakan dengan jual beli yang halal." in response["jawaban_llm"]
    assert "Berdasarkan rujukan yang tersedia" not in response["jawaban_llm"]


def test_ensure_session_budget_raises_when_client_total_exceeds_limit():
    service = build_service()

    with pytest.raises(SessionBudgetExceededError):
        service.ensure_session_budget(
            pertanyaan="Jelaskan riba",
            riwayat_percakapan=[],
            session_total_chars=service._session_char_budget + 1,
        )


def test_ensure_session_budget_raises_when_client_token_total_exceeds_limit():
    service = build_service()

    with pytest.raises(SessionBudgetExceededError):
        service.ensure_session_budget(
            pertanyaan="Jelaskan riba",
            riwayat_percakapan=[],
            session_total_chars=0,
            session_total_tokens=service._session_token_budget + 1,
        )


def test_ensure_session_budget_uses_estimation_when_client_total_missing():
    service = build_service()
    history = [
        type("Item", (), {"konten": "Apa itu riba?"})(),
        type("Item", (), {"konten": "Riba diharamkan."})(),
    ]

    service.ensure_session_budget(
        pertanyaan="Jelaskan lagi",
        riwayat_percakapan=history,
        session_total_chars=0,
        session_total_tokens=0,
    )


def test_get_threshold_identity_is_zero():
    service = build_service()
    threshold = service._get_threshold("siapa kamu dan apa fungsi sistem ini?")

    assert threshold == 0.0


def test_build_special_response_identity_returns_query_response():
    service = build_service()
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


def test_needs_retrieval_escalation_for_borderline_score():
    service = build_service()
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
