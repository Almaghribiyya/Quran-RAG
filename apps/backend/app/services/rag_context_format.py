import re
from dataclasses import dataclass

from app.services.query_intent import normalize_query_text
from app.services.rag_text import clip_text


@dataclass(frozen=True)
class ContextLimits:
    max_arabic_chars: int
    max_transliteration_chars: int
    max_terjemahan_chars: int
    max_tafsir_wajiz_chars: int
    max_tafsir_tahlili_chars: int
    max_tafsir_tahlili_compact_chars: int
    max_context_total_chars: int


def _sentence_split(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text or "") if part.strip()]


def _tokenize_for_overlap(text: str) -> set[str]:
    normalized = normalize_query_text(text)
    return {token for token in normalized.split() if len(token) >= 3}


def _extractive_compress_text(
    text: str,
    query_text: str,
    max_chars: int,
    max_sentences: int,
) -> str:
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

    scored: list[tuple[int, int, str]] = []
    for idx, sentence in enumerate(sentences):
        sent_tokens = _tokenize_for_overlap(sentence)
        overlap = len(query_tokens.intersection(sent_tokens))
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
    terjemahan = clip_text(chunk.terjemahan, limits.max_terjemahan_chars)
    tafsir_wajiz = clip_text(chunk.tafsir_wajiz, limits.max_tafsir_wajiz_chars)
    tafsir_tahlili = clip_text(
        chunk.tafsir_tahlili,
        limits.max_tafsir_tahlili_compact_chars if compact else limits.max_tafsir_tahlili_chars,
    )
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
    ordered_chunks = _order_chunks_for_prompt(chunks) if reorder_for_lost_middle else list(chunks)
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
    return compact_context[: limits.max_context_total_chars].rstrip() + "..."
