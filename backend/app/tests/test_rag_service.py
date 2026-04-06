# test untuk RAGService, logika inti pipeline rag.
# semua test ini murni unit test async, tidak butuh Qdrant, LLM,
# atau koneksi jaringan apapun.

import pytest
from unittest.mock import MagicMock, AsyncMock
from types import SimpleNamespace

from app.config import Settings
from app.models.schemas import QueryResponse
from app.services.embedding_service import EmbeddingService, RetrievedChunk
from app.services.llm_service import LLMService, FALLBACK_MESSAGE
from app.services.rag_service import RAGService, NO_DATA_MESSAGE, LOW_RELEVANCE_MESSAGE


def _make_chunk(
    score: float, surah: str = "Al-Fatihah", ayat: int = 1, surah_num: int = 1,
) -> RetrievedChunk:
    """Bikin RetrievedChunk dummy untuk testing."""
    return RetrievedChunk(
        score=score,
        surah=surah_num,
        nama_surah=surah,
        ayat=ayat,
        teks_arab="بِسْمِ اللَّهِ",
        transliterasi="Bismillāh",
        terjemahan="Dengan nama Allah",
        tafsir_wajiz="Tafsir ringkas.",
        tafsir_tahlili="Tafsir lengkap.",
        kategori_surah="Makkiyyah",
        chunk_index=0,
        total_chunks=1,
    )


def _make_rag_service(
    chunks: list[RetrievedChunk],
    llm_answer: str = "Jawaban dari LLM.",
    threshold: float = 0.80,
) -> RAGService:
    """Bikin RAGService dengan mock async dependencies."""
    mock_embedding = MagicMock(spec=EmbeddingService)
    mock_embedding.retrieve = AsyncMock(return_value=chunks)

    mock_llm = MagicMock(spec=LLMService)
    mock_llm.generate = AsyncMock(return_value=llm_answer)

    settings = MagicMock(spec=Settings)
    settings.similarity_threshold = threshold
    settings.rag_max_arabic_chars = 260
    settings.rag_max_transliteration_chars = 180
    settings.rag_max_terjemahan_chars = 360
    settings.rag_max_tafsir_wajiz_chars = 480
    settings.rag_max_tafsir_tahlili_chars = 900
    settings.rag_max_tafsir_tahlili_compact_chars = 380
    settings.rag_max_context_total_chars = 5200
    settings.rag_max_history_item_chars = 260
    settings.hybrid_bm25_enabled = True
    settings.hybrid_bm25_alpha = 0.75
    settings.hybrid_bm25_candidate_pool = 12

    return RAGService(
        embedding_service=mock_embedding,
        llm_service=mock_llm,
        settings=settings,
    )


@pytest.mark.asyncio
async def test_no_chunks_returns_no_data_message():
    """Retrieval 0 chunk harus kembalikan pesan no-data."""
    rag = _make_rag_service(chunks=[])
    result = await rag.answer("Apa itu iman?")

    assert result.status == "success"
    assert result.jawaban_llm == NO_DATA_MESSAGE
    assert result.referensi == []
    assert result.skor_tertinggi == 0.0


@pytest.mark.asyncio
async def test_low_score_triggers_negative_rejection():
    """Skor tertinggi di bawah threshold harus trigger negative rejection."""
    low_score_chunks = [_make_chunk(score=0.65)]
    rag = _make_rag_service(chunks=low_score_chunks, threshold=0.80)
    result = await rag.answer("Pertanyaan tidak relevan?")

    assert result.jawaban_llm == LOW_RELEVANCE_MESSAGE
    assert result.skor_tertinggi == 0.65
    assert result.referensi == []


@pytest.mark.asyncio
async def test_stream_low_score_rejection_returns_empty_references():
    """Mode stream pada low-score rejection tidak boleh mengirim referensi."""
    low_score_chunks = [_make_chunk(score=0.65)]
    rag = _make_rag_service(chunks=low_score_chunks, threshold=0.80)

    events = []
    async for event in rag.stream_answer("Pertanyaan tidak relevan?", top_k=3):
        events.append(event)

    assert len(events) == 1
    assert events[0]["type"] == "complete"
    response = events[0]["response"]
    assert response["jawaban_llm"] == LOW_RELEVANCE_MESSAGE
    assert response["referensi"] == []


@pytest.mark.asyncio
async def test_high_score_calls_llm():
    """Skor di atas threshold harus panggil LLM."""
    chunks = [_make_chunk(score=0.85, surah="Al-Baqarah", ayat=255)]
    rag = _make_rag_service(chunks=chunks, llm_answer="Ayat Kursi menjelaskan...")
    result = await rag.answer("Apa itu Ayat Kursi?")

    assert result.jawaban_llm.startswith("Ayat Kursi menjelaskan...")
    assert "**Rujukan ayat:**" in result.jawaban_llm
    assert "- Al-Baqarah:255" in result.jawaban_llm
    assert result.skor_tertinggi == 0.85
    assert len(result.referensi) == 1
    assert result.referensi[0].surah == "Al-Baqarah"
    assert result.referensi[0].ayat == 255
    assert result.referensi[0].jenis_tafsir == ["Wajiz", "Tahlili"]


@pytest.mark.asyncio
async def test_generated_reference_block_is_replaced_by_retrieval_reference():
    """Blok rujukan dari model harus diganti dengan rujukan retrieval."""
    chunks = [_make_chunk(score=0.86, surah="Al-Baqarah", ayat=275)]
    llm_raw_answer = (
        "Riba dilarang dalam Al-Qur'an.\n\n"
        "**Rujukan ayat:**\n"
        "- Al-Ma'idah:3"
    )
    rag = _make_rag_service(chunks=chunks, llm_answer=llm_raw_answer)

    result = await rag.answer("Apa hukum riba?")

    assert "- Al-Ma'idah:3" not in result.jawaban_llm
    assert "- Al-Baqarah:275" in result.jawaban_llm


@pytest.mark.asyncio
async def test_repeated_identical_query_uses_cached_answer_for_consistency():
    """Query identik dengan referensi sama harus pakai cache jawaban."""
    chunks = [_make_chunk(score=0.86, surah="Al-Baqarah", ayat=275)]
    rag = _make_rag_service(chunks=chunks, llm_answer="Riba diharamkan dalam Islam.")

    first = await rag.answer("Apa hukum riba menurut Al-Qur'an?")
    second = await rag.answer("Apa hukum riba menurut Al-Qur'an?")

    assert first.jawaban_llm == second.jawaban_llm
    rag._llm.generate.assert_awaited_once()


@pytest.mark.asyncio
async def test_multiple_chunks_sorted_by_score():
    """Referensi harus urut dari skor tertinggi."""
    chunks = [
        _make_chunk(score=0.90, surah="Al-Ikhlas", ayat=1, surah_num=112),
        _make_chunk(score=0.75, surah="Al-Falaq", ayat=1, surah_num=113),
        _make_chunk(score=0.60, surah="An-Nas", ayat=1, surah_num=114),
    ]
    rag = _make_rag_service(chunks=chunks)
    result = await rag.answer("Apa itu tauhid?")

    assert len(result.referensi) == 3
    scores = [r.skor_kemiripan for r in result.referensi]
    assert scores == sorted(scores, reverse=True)


def test_build_context_is_compact_and_bounded():
    """Konteks harus dibatasi panjangnya dan tetap menyimpan info inti surah:ayat."""
    long_text = "x" * 6000
    chunks = [
        _make_chunk(score=0.95, surah="Al-Fatihah", ayat=1),
        _make_chunk(score=0.92, surah="Al-Baqarah", ayat=255),
    ]
    for chunk in chunks:
        chunk.teks_arab = long_text
        chunk.transliterasi = long_text
        chunk.terjemahan = long_text
        chunk.tafsir_wajiz = long_text
        chunk.tafsir_tahlili = long_text

    rag = _make_rag_service(chunks=chunks)
    context = rag._build_context(chunks)

    assert "Skor:" not in context
    assert "Surah Al-Fatihah:1" in context
    assert "Surah Al-Baqarah:255" in context
    assert len(context) <= rag._max_context_total_chars + 3


def test_build_riwayat_is_trimmed():
    """Riwayat percakapan harus dipangkas sesuai batas per item."""
    riwayat = [
        SimpleNamespace(peran="user", konten="a" * 3000),
        SimpleNamespace(peran="ai", konten="b" * 3000),
    ]

    rag = _make_rag_service(chunks=[])
    built = rag._build_riwayat(riwayat)

    assert "Pengguna:" in built
    assert "Asisten:" in built
    assert "..." in built
    assert len(built) < 800


@pytest.mark.asyncio
async def test_exact_threshold_passes():
    """Skor yang tepat sama dengan threshold harus lolos gate."""
    chunks = [_make_chunk(score=0.80)]
    rag = _make_rag_service(chunks=chunks, threshold=0.80)
    result = await rag.answer("Pertanyaan pas threshold?")

    assert result.jawaban_llm != LOW_RELEVANCE_MESSAGE


@pytest.mark.asyncio
async def test_response_schema_completeness():
    """Response harus punya semua field yang diperlukan."""
    chunks = [_make_chunk(score=0.80)]
    rag = _make_rag_service(chunks=chunks)
    result = await rag.answer("Test schema?")

    assert hasattr(result, "status")
    assert hasattr(result, "pertanyaan")
    assert hasattr(result, "jawaban_llm")
    assert hasattr(result, "referensi")
    assert hasattr(result, "skor_tertinggi")


@pytest.mark.asyncio
async def test_off_domain_query_rejected_early_without_retrieve_or_llm():
    """Query non-domain harus ditolak dini tanpa retrieve dan tanpa LLM call."""
    chunks = [_make_chunk(score=0.99)]  # tidak boleh dipakai jika early rejection berjalan
    rag = _make_rag_service(chunks=chunks)

    result = await rag.answer("Jelaskan teori relativitas umum Einstein secara lengkap")

    assert result.jawaban_llm == LOW_RELEVANCE_MESSAGE
    assert result.referensi == []
    assert result.skor_tertinggi == 0.0
    rag._embedding.retrieve.assert_not_awaited()
    rag._llm.generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_off_domain_keyword_with_quran_context_should_not_early_reject():
    """Jika ada konteks Al-Qur'an eksplisit, query tetap diproses normal."""
    chunks = [_make_chunk(score=0.85)]
    rag = _make_rag_service(chunks=chunks, llm_answer="Al-Qur'an mendorong tadabbur alam.")

    result = await rag.answer("Apa kata Al-Qur'an tentang teori relativitas?")

    assert result.jawaban_llm.startswith("Al-Qur'an mendorong tadabbur alam.")
    assert "**Rujukan ayat:**" in result.jawaban_llm
    rag._embedding.retrieve.assert_awaited_once()
    rag._llm.generate.assert_awaited_once()
