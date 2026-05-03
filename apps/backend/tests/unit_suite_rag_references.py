from unit_suite_support import ROOT_DIR  # noqa: F401
from app.models.schemas import ReferensiItem
from app.services.query_intent import QueryIntent, QueryIntentKind
from app.services.rag_references import align_answer_citations, select_answer_aligned_references


def _build_ref(surah: str, ayat: int) -> ReferensiItem:
    return ReferensiItem(
        skor_kemiripan=0.9,
        surah=surah,
        ayat=ayat,
        juz=0,
        halaman=0,
        teks_arab="...",
        terjemahan="...",
        transliterasi="",
        tafsir_wajiz="...",
        tafsir_tahlili="...",
    )


def test_select_answer_aligned_references_keeps_multiple_refs_for_thematic_answer():
    intent = QueryIntent(
        kind=QueryIntentKind.ASK_TEMA,
        normalized_query="ayat tentang shalat",
        retrieval_query="ayat tentang shalat",
    )
    refs = [
        _build_ref("Al-Baqarah", 43),
        _build_ref("Taha", 132),
        _build_ref("An-Nisa", 103),
    ]

    selected = select_answer_aligned_references(
        "Perintah shalat tampak pada Surah Al-Baqarah:43 dan Taha:132.",
        refs,
        intent,
    )

    assert len(selected) == 2
    assert selected[0].surah == "Al-Baqarah"
    assert selected[1].surah == "Taha"


def test_select_answer_aligned_references_falls_back_to_top_refs_for_story():
    intent = QueryIntent(
        kind=QueryIntentKind.ASK_KISAH,
        normalized_query="kisah nabi musa",
        retrieval_query="kisah nabi musa",
    )
    refs = [
        _build_ref("Al-Qasas", 14),
        _build_ref("Taha", 9),
        _build_ref("Al-A'raf", 103),
    ]

    selected = select_answer_aligned_references(
        "Kisah Nabi Musa menekankan keteguhan dan tawakal.",
        refs,
        intent,
    )

    assert len(selected) == 3


def test_select_answer_aligned_references_returns_empty_for_no_answer_text():
    intent = QueryIntent(
        kind=QueryIntentKind.ASK_TEMA,
        normalized_query="ayat tentang perempuan bekerja",
        retrieval_query="ayat tentang perempuan bekerja",
    )
    refs = [
        _build_ref("Al-Ahzab", 31),
        _build_ref("An-Nisa", 135),
    ]

    selected = select_answer_aligned_references(
        "Mohon maaf, saya tidak menemukan ayat dalam sumber yang tersedia yang secara spesifik membahas topik ini.",
        refs,
        intent,
    )

    assert selected == []


def test_align_answer_citations_skips_footer_for_no_answer_text():
    intent = QueryIntent(
        kind=QueryIntentKind.ASK_TEMA,
        normalized_query="ayat tentang perempuan bekerja",
        retrieval_query="ayat tentang perempuan bekerja",
    )
    refs = [_build_ref("Al-Ahzab", 31)]
    answer = "Mohon maaf, saya tidak menemukan ayat dalam sumber yang tersedia."

    aligned = align_answer_citations(answer, refs, intent)

    assert aligned == answer
