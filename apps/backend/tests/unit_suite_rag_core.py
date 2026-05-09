from unit_suite_support import ROOT_DIR  # noqa: F401
from app.models.schemas import ReferensiItem
from app.services import rag_helpers as helpers
from app.services.query_intent import QueryIntent, QueryIntentKind, is_greeting_query
from app.services.rag_retrieval import RetrievalConfig, RetrievalCoordinator
from app.services.rag_service import RAGService, SessionBudgetExceededError


def _build_ref(surah: str, ayat: int) -> ReferensiItem:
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
        "Chunk",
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
