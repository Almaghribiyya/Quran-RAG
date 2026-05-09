from unit_suite_support import ROOT_DIR  # noqa: F401
from app.models.schemas import ReferensiItem
from app.services.query_intent import QueryIntent, QueryIntentKind
from app.services.rag_references import (
    align_answer_citations,
    remove_unsupported_reference_mentions,
    select_answer_aligned_references,
)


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
