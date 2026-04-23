import pytest
import sys
from pathlib import Path
from unittest.mock import AsyncMock

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.services.embedding_service import sanitize_runtime_text
from app.services.query_intent import (
    QueryIntent,
    QueryIntentKind,
    classify_query_intent,
)
from app.services.rag_service import RAGService
from app.services import rag_helpers as helpers


def _build_alias_intent(surah_name: str = "At-Taubah") -> QueryIntent:
    return QueryIntent(
        kind=QueryIntentKind.ASK_SURAH_METADATA,
        normalized_query="apa nama lain surah at taubah",
        retrieval_query="apa nama lain surah at taubah",
        explicit_surah=surah_name,
        explicit_surahs=[surah_name],
        explicit_ayat=None,
        requested_metadata_fields=[],
        full_scope_requested=False,
    )


def test_alias_metadata_answer_is_honest_when_alias_field_absent():
    answer = RAGService._build_surah_alias_metadata_answer(
        _build_alias_intent(),
        "apa nama lain surah at taubah",
    )

    assert "belum menemukan metadata alias resmi" in answer.lower()
    assert "al-bara" not in answer.lower()


def test_alias_metadata_answer_rejects_forced_reference_when_data_absent():
    answer = RAGService._build_surah_alias_metadata_answer(
        _build_alias_intent(),
        "berikan saya surah atau ayat yang secara eksplisit menyebutkan nama lain surah at taubah",
    )

    assert "belum menemukan ayat yang secara eksplisit" in answer.lower()
    assert "memaksakan rujukan" in answer.lower()


@pytest.mark.parametrize(
    ("raw_text", "expected_fragment"),
    [
        (
            "Nama lain surah At-Taubah adalah Al-Baraah. Informasi ini ditemukan dalam <conversation_history>",
            "Nama lain surah At-Taubah adalah Al-Baraah.",
        ),
        (
            "Jawaban ada di <user_context> dan <conversation_history>.",
            "Jawaban ada di",
        ),
    ],
)
def test_sanitize_llm_output_removes_internal_prompt_markers(raw_text: str, expected_fragment: str):
    cleaned = RAGService._sanitize_llm_output(raw_text)

    assert "<conversation_history>" not in cleaned
    assert "<user_context>" not in cleaned
    assert "conversation_history" not in cleaned.lower()
    assert "user_context" not in cleaned.lower()
    assert expected_fragment in cleaned


def test_postprocess_metadata_removes_source_leakage_tail():
    cleaned = RAGService._postprocess_answer_by_mode(
        "Nama lain surah At-Taubah belum tersedia. Informasi ini ditemukan dalam <conversation_history>",
        "metadata",
    )

    assert "conversation_history" not in cleaned.lower()
    assert cleaned == "Nama lain surah At-Taubah belum tersedia"


def test_align_answer_citations_only_keeps_reference_mentioned_in_answer_body():
    intent = QueryIntent(
        kind=QueryIntentKind.ASK_TEMA,
        normalized_query="hukum riba menurut al quran",
        retrieval_query="hukum riba menurut al quran",
    )
    refs = [
        {"surah": "Ar-Rum", "ayat": 39},
        {"surah": "Ar-Rum", "ayat": 38},
        {"surah": "Al-Baqarah", "ayat": 275},
    ]
    referensi = [
        type("Ref", (), ref)()  # lightweight stub with `surah` and `ayat`
        for ref in refs
    ]

    cleaned = RAGService._align_answer_citations(
        "Dalam Al-Qur'an, riba diterangkan antara lain pada Surah Ar-Rum:39.",
        referensi,
        intent,
    )

    assert "- Ar-Rum:39" in cleaned
    assert "- Ar-Rum:38" not in cleaned
    assert "- Al-Baqarah:275" not in cleaned


def test_align_answer_citations_detects_parenthetical_surah_number_format():
    intent = QueryIntent(
        kind=QueryIntentKind.ASK_TEMA,
        normalized_query="hukum riba menurut al quran",
        retrieval_query="hukum riba menurut al quran",
    )
    referensi = [
        type("Ref", (), {"surah": "Ali Imran", "ayat": 130})(),
        type("Ref", (), {"surah": "Ar-Rum", "ayat": 39})(),
        type("Ref", (), {"surah": "Al-Baqarah", "ayat": 279})(),
    ]

    cleaned = RAGService._align_answer_citations(
        (
            "Larangan riba dijelaskan pada Surah Ali Imran (3:130), "
            "Surah Ar-Rum (30:39), dan Surah Al-Baqarah (2:279)."
        ),
        referensi,
        intent,
    )

    assert "- Ali Imran:130" in cleaned
    assert "- Ar-Rum:39" in cleaned
    assert "- Al-Baqarah:279" in cleaned


def test_select_answer_aligned_references_detects_plain_surah_name_plus_ayat_number():
    intent = QueryIntent(
        kind=QueryIntentKind.ASK_TEMA,
        normalized_query="hukum riba menurut al quran",
        retrieval_query="hukum riba menurut al quran",
    )
    referensi = [
        type("Ref", (), {"surah": "Ali Imran", "ayat": 130})(),
        type("Ref", (), {"surah": "Ar-Rum", "ayat": 39})(),
        type("Ref", (), {"surah": "Al-Baqarah", "ayat": 279})(),
    ]

    filtered = RAGService._select_answer_aligned_references(
        (
            "Tiga ayat utama yang dibahas adalah Surah Ali Imran 130, "
            "Surah Ar-Rum 39, dan Surah Al-Baqarah 279."
        ),
        referensi,
        intent,
    )

    assert [f"{ref.surah}:{ref.ayat}" for ref in filtered] == [
        "Ali Imran:130",
        "Ar-Rum:39",
        "Al-Baqarah:279",
    ]


def test_select_answer_aligned_references_keeps_only_refs_mentioned_in_body():
    intent = QueryIntent(
        kind=QueryIntentKind.ASK_TEMA,
        normalized_query="hukum riba menurut al quran",
        retrieval_query="hukum riba menurut al quran",
    )
    referensi = [
        type("Ref", (), {"surah": "Ali Imran", "ayat": 130})(),
        type("Ref", (), {"surah": "Ar-Rum", "ayat": 39})(),
        type("Ref", (), {"surah": "Ar-Rum", "ayat": 38})(),
    ]

    filtered = RAGService._select_answer_aligned_references(
        "Pembahasan ini merujuk pada Surah Ali Imran (3:130) dan Surah Ar-Rum (30:39).",
        referensi,
        intent,
    )

    assert [f"{ref.surah}:{ref.ayat}" for ref in filtered] == [
        "Ali Imran:130",
        "Ar-Rum:39",
    ]


def test_strip_reference_mentions_for_summary_cleans_dangling_preposition():
    cleaned = RAGService._strip_reference_mentions_for_summary(
        "Riba dilarang dalam Ali Imran:130."
    )

    assert cleaned == "Riba dilarang."


def test_followup_detection_accepts_contextual_prompt_but_not_new_short_query():
    assert RAGService._looks_like_followup_query("jelaskan lagi maksud ayat tersebut")
    assert not RAGService._looks_like_followup_query("apa itu riba")


def test_should_use_history_detects_context_dependent_followup():
    assert RAGService._should_use_history_for_query("bagaimana penerapannya di kehidupan sekarang")
    assert RAGService._should_use_history_for_query("iya")
    assert not RAGService._should_use_history_for_query("hukum riba menurut al quran")


def test_build_recent_history_window_supports_longer_followup_context_window():
    history = [
        type("Item", (), {"peran": "user", "konten": "Apa hukum riba?"})(),
        type("Item", (), {"peran": "ai", "konten": "Riba dilarang, rujukan Al-Baqarah:275."})(),
        type("Item", (), {"peran": "user", "konten": "Apa dampaknya?"})(),
        type("Item", (), {"peran": "ai", "konten": "Dampak sosial ekonomi dijelaskan pada ayat lanjutan."})(),
        type("Item", (), {"peran": "user", "konten": "Bagaimana penerapannya di era modern?"})(),
        type("Item", (), {"peran": "ai", "konten": "Prinsip larangan riba tetap berlaku pada praktik modern."})(),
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
async def test_history_aware_retrieval_query_uses_history_for_context_dependent_followup():
    rag = RAGService.__new__(RAGService)
    rag._followup_history_turn_limit = 8
    rag._followup_history_item_chars = 320
    rag._followup_history_total_chars = 2800
    rag._llm = type("LLMStub", (), {})()
    rag._llm.rewrite_followup_query = AsyncMock(return_value="penerapan larangan riba pada praktik modern")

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


def test_followup_prioritizes_references_that_already_exist_in_history():
    rag = RAGService.__new__(RAGService)
    intent = QueryIntent(
        kind=QueryIntentKind.ASK_TEMA,
        normalized_query="jelaskan lagi maksud ayat tersebut",
        retrieval_query="jelaskan lagi maksud ayat tersebut",
    )
    chunks = [
        type(
            "Chunk",
            (),
            {"nama_surah": "Al-Baqarah", "ayat": 278, "score": 0.91},
        )(),
        type(
            "Chunk",
            (),
            {"nama_surah": "Ali Imran", "ayat": 130, "score": 0.88},
        )(),
        type(
            "Chunk",
            (),
            {"nama_surah": "Al-Baqarah", "ayat": 279, "score": 0.86},
        )(),
    ]
    history = [
        type("Item", (), {"peran": "ai", "konten": "Rujukan utama: Ali Imran:130 dan Al-Baqarah:279."})(),
    ]

    filtered = rag._prioritize_history_references_for_followup(
        chunks,
        intent,
        history,
    )

    assert [f"{chunk.nama_surah}:{chunk.ayat}" for chunk in filtered] == [
        "Ali Imran:130",
        "Al-Baqarah:279",
    ]


def test_sanitize_runtime_text_repairs_common_mojibake_characters():
    cleaned = sanitize_runtime_text("Ibnu Jar³r dan Abµ Hurairah dalam al-Qur′an")

    assert "Jarir" in cleaned
    assert "Abu Hurairah" in cleaned
    assert "Qur'an" in cleaned


def test_classify_query_intent_prioritizes_multi_surah_thematic_over_metadata():
    intent = classify_query_intent(
        "jelaskan ringkas tema riba pada surah ar-rum dan al-baqarah"
    )

    assert intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH
    assert len(intent.explicit_surahs) >= 2


def test_classify_query_intent_keeps_quran_metadata_for_explicit_metadata_fields():
    intent = classify_query_intent(
        "sebutkan juz dan halaman untuk ayat tentang riba"
    )

    assert intent.kind == QueryIntentKind.ASK_QURAN_METADATA
