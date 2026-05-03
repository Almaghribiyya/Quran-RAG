import pytest

from unit_suite_support import build_service
from app.services.query_intent import QueryIntentKind, autocorrect_query_text, classify_query_intent


@pytest.mark.parametrize(
    ("query", "kind", "surah", "ayat", "ayat_range"),
    [
        ("halo", QueryIntentKind.ASK_TEMA, None, None, []),
        ("hai", QueryIntentKind.ASK_TEMA, None, None, []),
        ("assalamualaikum", QueryIntentKind.ASK_TEMA, None, None, []),
        ("terima kasih", QueryIntentKind.ASK_TEMA, None, None, []),
        ("makasih", QueryIntentKind.ASK_TEMA, None, None, []),
        ("bantu saya", QueryIntentKind.ASK_TEMA, None, None, []),
        ("apa yang bisa kamu bantu", QueryIntentKind.ASK_SYSTEM_IDENTITY, None, None, []),
        ("jelaskan dengan ringkas identitas dan kegunaan kamu", QueryIntentKind.ASK_SYSTEM_IDENTITY, None, None, []),
        ("cara pakai", QueryIntentKind.ASK_TEMA, None, None, []),
        ("siapa kamu", QueryIntentKind.ASK_SYSTEM_IDENTITY, None, None, []),
        ("tolong ringkas percakapan ini", QueryIntentKind.ASK_CONVERSATION_SUMMARY, None, None, []),
        ("berikan saya surah al-a'la ayat 1", QueryIntentKind.ASK_AYAT_SPESIFIK, "Al-Ala", 1, []),
        ("berikan saya tafsir surah al-a'la ayat 1", QueryIntentKind.ASK_AYAT_SPESIFIK, "Al-Ala", 1, []),
        ("berikan saya tafsir ayat terakhir al-a'la", QueryIntentKind.ASK_AYAT_SPESIFIK, "Al-Ala", 19, [19]),
        ("coba tafsirkan 5 ayat terakhir dari surah Al-A'la", QueryIntentKind.ASK_TAFSIR_SURAH, "Al-Ala", None, [15, 16, 17, 18, 19]),
        ("tafsir 3 ayat pertama surah al ikhlas", QueryIntentKind.ASK_TAFSIR_SURAH, "Al-Ikhlas", None, [1, 2, 3]),
        ("tafsir surah al ikhlas ayat 1-4", QueryIntentKind.ASK_TAFSIR_SURAH, "Al-Ikhlas", None, [1, 2, 3, 4]),
        ("tafsir surah al baqarah ayat 275 sampai 279", QueryIntentKind.ASK_TAFSIR_SURAH, "Al-Baqarah", None, [275, 276, 277, 278, 279]),
        ("berikan ayat awal surah al-fatihah", QueryIntentKind.ASK_AYAT_SPESIFIK, "Al-Fatihah", 1, [1]),
        ("berikan ayat akhir surah an-nas", QueryIntentKind.ASK_AYAT_SPESIFIK, "An-Nas", 6, [6]),
        ("apa makna surah ar-rum ayat 39", QueryIntentKind.ASK_AYAT_SPESIFIK, "Ar-Rum", 39, []),
        ("ayat tentang sabar", QueryIntentKind.ASK_TEMA, None, None, []),
        ("ayat tentang zakat", QueryIntentKind.ASK_TEMA, None, None, []),
        ("apa hukum riba dalam al-qur'an", QueryIntentKind.ASK_TEMA, None, None, []),
        ("jelaskan tema sabar dalam al-qur'an", QueryIntentKind.ASK_TEMA, None, None, []),
        ("kisah nabi musa dalam al-qur'an", QueryIntentKind.ASK_KISAH, None, None, []),
        ("ceritakan kisah nabi yunus", QueryIntentKind.ASK_KISAH, None, None, []),
        ("sebutkan juz dan halaman untuk ayat tentang riba", QueryIntentKind.ASK_QURAN_METADATA, None, None, []),
        ("surah apa yang menjelaskan larangan riba", QueryIntentKind.ASK_TEMA, None, None, []),
        ("apa nama lain surah at taubah", QueryIntentKind.ASK_SURAH_METADATA, "At-Taubah", None, []),
        ("surah al-mulk makkiyah atau madaniyah", QueryIntentKind.ASK_QURAN_METADATA, "Al-Mulk", None, []),
        ("berapa jumlah ayat surah al-mulk", QueryIntentKind.ASK_QURAN_METADATA, "Al-Mulk", None, []),
        ("surah al-mulk nomor berapa", QueryIntentKind.ASK_QURAN_METADATA, "Al-Mulk", None, []),
        ("surah al-mulk nomor berapa dan jumlah ayatnya", QueryIntentKind.ASK_QURAN_METADATA, "Al-Mulk", None, []),
        ("tafsir surah yasin", QueryIntentKind.ASK_TAFSIR_SURAH, "Yasin", None, []),
        ("jelaskan kandungan surah al asr", QueryIntentKind.ASK_TAFSIR_SURAH, "Al-Asr", None, []),
        ("ringkas tema riba pada surah ar-rum dan al-baqarah", QueryIntentKind.ASK_TAFSIR_SURAH, "Ar-Rum", None, []),
        ("jelaskan lagi maksud ayat tersebut", QueryIntentKind.ASK_TEMA, None, None, []),
        ("bagaimana penerapannya di kehidupan sekarang", QueryIntentKind.ASK_TEMA, None, None, []),
        ("yang terakhir", QueryIntentKind.ASK_TEMA, None, None, []),
        ("ok", QueryIntentKind.ASK_TEMA, None, None, []),
        ("berikan saya tafsir surah ini ayat 5", QueryIntentKind.ASK_AYAT_SPESIFIK, None, 5, []),
        ("jelaskan tafsiq surah ini ayat 7", QueryIntentKind.ASK_AYAT_SPESIFIK, None, 7, []),
        ("berikan penjelasan tentang tafsir surah ini ayat 3", QueryIntentKind.ASK_AYAT_SPESIFIK, None, 3, []),
        ("berikan penjasan tafsiq surh al ikhlas ayt 3", QueryIntentKind.ASK_AYAT_SPESIFIK, "Al-Ikhlas", 3, []),
    ],
)
def test_query_intent_matrix(query, kind, surah, ayat, ayat_range):
    intent = classify_query_intent(query)

    assert intent.kind == kind
    assert intent.explicit_surah == surah
    assert intent.explicit_ayat == ayat
    assert intent.explicit_ayat_range == ayat_range


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("jelaskan tafsiq surh al ikhlas ayt 3", "jelaskan tafsir surah al ikhlas ayat 3"),
        ("berikan penjasan ttg alquran", "berikan penjelasan tentang al quran"),
    ],
)
def test_autocorrect_query_text_fixes_common_typos(query, expected):
    assert autocorrect_query_text(query) == expected


@pytest.mark.parametrize(
    ("query", "expected_snippet"),
    [
        ("halo", "Halo, saya siap membantu"),
        ("terima kasih", "Sama-sama"),
        ("bantu saya", "Saya bisa membantu"),
        ("cara pakai", "Saya bisa membantu"),
        ("ok", "Baik. Silakan lanjutkan"),
        ("jelaskan lagi maksud ayat tersebut", "Saya membutuhkan konteks yang lebih spesifik"),
        ("ya, bahas lebih jauh", "Saya membutuhkan konteks yang lebih spesifik"),
        ("berikan saya tafsir surah ini ayat 5", "Saya membutuhkan nama surah terlebih dahulu"),
    ],
)
def test_special_response_matrix_without_history(query, expected_snippet):
    service = build_service()
    intent = classify_query_intent(query)

    response = service._build_special_response(intent, query, [])

    assert response is not None
    assert response.referensi == []
    assert expected_snippet in response.jawaban_llm


def test_context_dependent_followup_with_history_stays_non_special():
    service = build_service()
    query = "jelaskan lagi maksud ayat tersebut"
    intent = classify_query_intent(query)
    history = [type("Item", (), {"peran": "ai", "konten": "Rujukan utama: Al-Baqarah:275."})()]

    response = service._build_special_response(intent, query, history)

    assert response is None


def test_help_response_stays_reference_free_and_user_friendly():
    service = build_service()
    query = "bantu saya"
    intent = classify_query_intent(query)

    response = service._build_special_response(intent, query, [])

    assert response is not None
    assert response.referensi == []
    assert "Contoh pertanyaan" in response.jawaban_llm
    assert "Al-A'la" in response.jawaban_llm


def test_identity_response_omits_overly_technical_capability_bullets():
    service = build_service()
    query = "siapa kamu dan apa yang bisa kamu lakukan?"
    intent = classify_query_intent(query)

    response = service._build_special_response(intent, query, [])

    assert response is not None
    assert "Toleransi Typo" not in response.jawaban_llm
    assert "Bahasa Awam" not in response.jawaban_llm
    assert "Konteks Cerdas" not in response.jawaban_llm


@pytest.mark.parametrize(
    "query",
    [
        "berapa jumlah ayat surah al-mulk",
        "surah al-mulk nomor berapa",
        "surah al-mulk nomor berapa dan jumlah ayatnya",
    ],
)
def test_direct_surah_metadata_queries_fall_through_to_retrieval_pipeline(query):
    service = build_service()
    intent = classify_query_intent(query)

    response = service._build_special_response(intent, query, [])

    assert response is None
