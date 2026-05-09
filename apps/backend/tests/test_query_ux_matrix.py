import pytest

from unit_suite_support import build_service
from app.services.query_intent import (
    QueryIntentKind,
    autocorrect_query_text,
    classify_query_intent,
    is_sensitive_refusal_query,
)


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


def test_context_dependent_followup_without_history_needs_clarification():
    service = build_service()
    query = "jelaskan lagi maksud ayat tersebut"
    intent = classify_query_intent(query)
    response = service._build_special_response(intent, query, [])
    assert response is not None
    assert response.referensi == []
    assert "membutuhkan konteks yang lebih spesifik" in response.jawaban_llm.lower()
