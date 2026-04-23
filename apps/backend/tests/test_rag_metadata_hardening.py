import pytest
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.services.embedding_service import sanitize_runtime_text
from app.services.query_intent import QueryIntent, QueryIntentKind
from app.services.rag_service import RAGService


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
