"""
Why: File ini mengelola penyusunan teks konteks (Context Builder) dan optimalisasi token secara ketat untuk diumpankan ke dalam context window LLM.
Kegunaan & Manfaat: Menyediakan skema kompresi teks ekstraktif (berbasis pembagian kalimat dan perhitungan overlap token query) serta penataan ulang urutan data chunk untuk memitigasi fenomena bias "lost-in-the-middle" pada LLM. File ini memastikan teks konteks Al-Qur'an (terjemahan, tafsir, metadata) dikemas secara padat, relevan, dan tidak melewati batas maksimum kapasitas karakter (Context Limits).

Referensi & Dependensi:
- Lost in the Middle (Mitigation Theory): https://arxiv.org/abs/2307.03172
- Extractive Summarization Concept: https://www.sciencedirect.com/topics/computer-science/extractive-summarization
- Dataclasses Python standard library: https://docs.python.org/3/library/dataclasses.html
"""

import re
from dataclasses import dataclass

from app.services.query_intent import normalize_query_text
from app.services.rag_text import clip_text


@dataclass(frozen=True)
class ContextLimits:
    """
    Kontrak penampung konfigurasi batas maksimum karakter untuk setiap field teks Al-Qur'an dan total gabungan konteks.
    Tujuan: Menjamin imutabilitas (frozen=True) nilai limitasi token agar tidak dapat diubah secara tidak sengaja di tingkat runtime.
    """
    max_arabic_chars: int
    max_transliteration_chars: int
    max_terjemahan_chars: int
    max_tafsir_wajiz_chars: int
    max_tafsir_tahlili_chars: int
    max_tafsir_tahlili_compact_chars: int
    max_context_total_chars: int


def _sentence_split(text: str) -> list[str]:
    """
    Memecah blok teks panjang menjadi daftar kalimat terpisah menggunakan pembatas tanda baca (RegEx Lookbehind).
    Tujuan: Menyediakan potongan kalimat yang bersih untuk dianalisis kepentingannya oleh mesin kompresi ekstraktif.
    """
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text or "") if part.strip()]


def _tokenize_for_overlap(text: str) -> set[str]:
    """
    Melakukan normalisasi teks dan ekstraksi kata (token) unik dengan panjang minimal 3 karakter.
    Tujuan: Membuang kata hubung (stop words pendek) guna meningkatkan akurasi pencocokan kata kunci (overlap similarity).
    """
    normalized = normalize_query_text(text)
    return {token for token in normalized.split() if len(token) >= 3}


def _extractive_compress_text(
    text: str,
    query_text: str,
    max_chars: int,
    max_sentences: int,
) -> str:
    """
    Memadatkan teks panjang secara ekstraktif dengan hanya mengambil kalimat yang memiliki kecocokan (overlap) tertinggi dengan query pengguna.
    Tujuan: Mereduksi ukuran token tafsir yang sangat panjang namun tetap mempertahankan kalimat paling informatif/esensial bagi LLM.
    """
    if not text:
        return ""
    text = text.strip()
    if len(text) <= max_chars and max_sentences <= 0:
        return text

    sentences = _sentence_split(text)
    if not sentences:
        return clip_text(text, max_chars)

    query_tokens = _tokenize_for_overlap(query_text)
    if not query_tokens:
        return clip_text(" ".join(sentences), max_chars)

    # Melakukan penilaian (scoring) bobot kepentingan setiap kalimat berdasarkan jumlah kecocokan token query
    scored: list[tuple[int, int, str]] = []
    for idx, sentence in enumerate(sentences):
        sent_tokens = _tokenize_for_overlap(sentence)
        overlap = len(query_tokens.intersection(sent_tokens))
        # Menggunakan invers indeks (-idx) sebagai tie-breaker untuk memprioritaskan kalimat yang muncul lebih awal jika skor sama
        scored.append((overlap, -idx, sentence))

    scored.sort(reverse=True)
    selected = [sentence for _, _, sentence in scored[: max(1, max_sentences)]]
    if not selected:
        return clip_text(text, max_chars)

    # Pertahankan urutan asli agar alur tetap natural dan tidak memelintir makna.
    selected_set = set(selected)
    ordered = [sentence for sentence in sentences if sentence in selected_set]
    return clip_text(" ".join(ordered).strip(), max_chars)


def _order_chunks_for_prompt(chunks):
    """
    Menata ulang susunan baris chunk data berdasarkan mitigasi bias atensi dokumen pada model LLM.
    Tujuan: Meletakkan dokumen paling relevan (skor #1) di awal prompt, dan dokumen relevan kedua (skor #2) di paling akhir, karena LLM cenderung mengabaikan informasi di tengah prompt panjang.
    """
    ordered = list(chunks or [])
    if len(ordered) <= 2:
        return ordered
    # Mitigasi lost-in-the-middle: skor #1 di awal, skor #2 di akhir.
    return [ordered[0], *ordered[2:], ordered[1]]


def _build_chunk_block(
    chunk,
    compact: bool,
    limits: ContextLimits,
    query_text: str = "",
    enable_extractive_compression: bool = True,
    evidence_sentences_per_field: int = 2,
) -> str:
    """
    Merakit satu blok data ayat Al-Qur'an lengkap beserta teks terjemahan, tafsir, dan penanda metadata ke dalam format string terstruktur.
    Tujuan: Mendukung dua mode tampilan (Reguler dan Compact) untuk disesuaikan secara adaptif dengan kapasitas ruang tampung token window.
    """
    terjemahan = clip_text(chunk.terjemahan, limits.max_terjemahan_chars)
    tafsir_wajiz = clip_text(chunk.tafsir_wajiz, limits.max_tafsir_wajiz_chars)
    tafsir_tahlili = clip_text(
        chunk.tafsir_tahlili,
        limits.max_tafsir_tahlili_compact_chars if compact else limits.max_tafsir_tahlili_chars,
    )
    
    # Mengeksekusi pemadatan teks kalimat berbasis kemiripan query jika fitur kompresi diaktifkan
    if enable_extractive_compression:
        terjemahan = _extractive_compress_text(
            chunk.terjemahan,
            query_text=query_text,
            max_chars=limits.max_terjemahan_chars,
            max_sentences=evidence_sentences_per_field,
        )
        tafsir_wajiz = _extractive_compress_text(
            chunk.tafsir_wajiz,
            query_text=query_text,
            max_chars=limits.max_tafsir_wajiz_chars,
            max_sentences=evidence_sentences_per_field,
        )
        tafsir_tahlili = _extractive_compress_text(
            chunk.tafsir_tahlili,
            query_text=query_text,
            max_chars=(
                limits.max_tafsir_tahlili_compact_chars
                if compact
                else limits.max_tafsir_tahlili_chars
            ),
            max_sentences=evidence_sentences_per_field,
        )

    catatan = f"\nCatatan Kaki: {chunk.catatan_kaki}" if getattr(chunk, "catatan_kaki", "") else ""
    metadata = f" [Juz {getattr(chunk, 'juz', 0)} | Hal {getattr(chunk, 'halaman', 0)} | {getattr(chunk, 'kategori_surah', '')}]"

    # Menyusun bentuk teks string final berdasarkan flag tingkat kepadatan data (mode compact membuang teks transliterasi)
    if compact:
        return (
            f"Surah {chunk.nama_surah}:{chunk.ayat}{metadata}\n"
            f"Arab: {clip_text(chunk.teks_arab, limits.max_arabic_chars)}\n"
            f"Terjemahan: {terjemahan}\n"
            f"Tafsir Wajiz: {tafsir_wajiz}\n"
            f"Tafsir Tahlili (dipadatkan): {tafsir_tahlili}{catatan}"
        )
    return (
        f"Surah {chunk.nama_surah}:{chunk.ayat}{metadata}\n"
        f"Arab: {clip_text(chunk.teks_arab, limits.max_arabic_chars)}\n"
        f"Transliterasi: {clip_text(chunk.transliterasi, limits.max_transliteration_chars)}\n"
        f"Terjemahan: {terjemahan}\n"
        f"Tafsir Wajiz: {tafsir_wajiz}\n"
        f"Tafsir Tahlili: {tafsir_tahlili}{catatan}"
    )


def build_context(
    chunks,
    limits: ContextLimits,
    query_text: str = "",
    enable_extractive_compression: bool = True,
    evidence_sentences_per_field: int = 2,
    reorder_for_lost_middle: bool = True,
) -> str:
    """
    Fungsi eksternal utama untuk membangun seluruh gabungan blok teks konteks ayat rujukan RAG.
    Tujuan: Menerapkan skema fallback bertingkat (Reguler -> Compact -> Hard Truncation) untuk menjamin string hasil rakitan tidak akan pernah melampaui batas max_context_total_chars.
    """
    # Langkah 1: Urutkan ulang chunk jika flag lost-in-the-middle aktif untuk optimasi kognitif LLM
    ordered_chunks = _order_chunks_for_prompt(chunks) if reorder_for_lost_middle else list(chunks)
    
    # Langkah 2: Coba bangun konteks menggunakan format reguler (lengkap) terlebih dahulu
    context = "\n\n".join(
        _build_chunk_block(
            chunk,
            compact=False,
            limits=limits,
            query_text=query_text,
            enable_extractive_compression=enable_extractive_compression,
            evidence_sentences_per_field=evidence_sentences_per_field,
        )
        for chunk in ordered_chunks
    )
    if len(context) <= limits.max_context_total_chars:
        return context

    # Langkah 3: Jika format reguler terlalu panjang, lakukan fallback otomatis ke mode compact (pemadatan intensif)
    compact_context = "\n\n".join(
        _build_chunk_block(
            chunk,
            compact=True,
            limits=limits,
            query_text=query_text,
            enable_extractive_compression=enable_extractive_compression,
            evidence_sentences_per_field=evidence_sentences_per_field,
        )
        for chunk in ordered_chunks
    )
    if len(compact_context) <= limits.max_context_total_chars:
        return compact_context
        
    # Langkah 4: Jika mode compact pun masih melampaui batas, lakukan pemotongan paksa (hard truncation) pada ujung teks
    return compact_context[: limits.max_context_total_chars].rstrip() + "..."