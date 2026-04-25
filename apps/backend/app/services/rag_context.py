import re
from dataclasses import dataclass

from app.models.schemas import ReferensiItem
from app.services.query_intent import QueryIntent, QueryIntentKind, normalize_query_text
from app.services.rag_history import should_use_history_for_query
from app.services.rag_references import (
    extract_allowed_history_reference_keys,
    normalize_reference_surah_key,
)
from app.services.rag_text import clip_text
from app.services.surah_utils import sanitize_runtime_text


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


def query_requests_verse_reference(normalized_query: str) -> bool:
    return bool(
        re.search(
            r"\b(ayat|rujukan|dalil|surah\s+berapa|surat\s+berapa|teks\s+arab)\b",
            normalized_query,
        )
    )


def resolve_top_k(intent: QueryIntent, requested_top_k: int) -> int:
    safe_top_k = max(1, min(requested_top_k, 5))
    if intent.kind in {QueryIntentKind.ASK_SYSTEM_IDENTITY, QueryIntentKind.ASK_AYAT_SPESIFIK}:
        return 1
    if intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH:
        if len(intent.explicit_surahs) >= 2:
            return max(safe_top_k, 8 if intent.full_scope_requested else 4)
        return max(safe_top_k, 3)
    if intent.kind in {
        QueryIntentKind.ASK_SURAH_METADATA,
        QueryIntentKind.ASK_ENTITY_ALIAS,
        QueryIntentKind.ASK_QURAN_METADATA,
    }:
        return max(safe_top_k, 3)
    return min(safe_top_k, 3)


def resolve_user_reference_limit(intent: QueryIntent, pertanyaan: str) -> int:
    normalized = normalize_query_text(pertanyaan)
    if intent.kind in {QueryIntentKind.ASK_CONVERSATION_SUMMARY, QueryIntentKind.ASK_SYSTEM_IDENTITY}:
        return 0

    metadata_intents = {
        QueryIntentKind.ASK_SURAH_METADATA,
        QueryIntentKind.ASK_ENTITY_ALIAS,
        QueryIntentKind.ASK_QURAN_METADATA,
    }
    if intent.kind in metadata_intents and not query_requests_verse_reference(normalized):
        return 0
    if intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK:
        return 1
    if intent.kind in {QueryIntentKind.ASK_TAFSIR_SURAH, QueryIntentKind.ASK_KISAH}:
        return 3
    return 3


def select_user_references(
    intent: QueryIntent,
    pertanyaan: str,
    referensi: list[ReferensiItem],
) -> list[ReferensiItem]:
    if not referensi:
        return []
    ref_limit = resolve_user_reference_limit(intent, pertanyaan)
    return referensi[:ref_limit] if ref_limit > 0 else []


def build_reference_signature(referensi: list[ReferensiItem]) -> str:
    return "|".join(f"{r.surah}:{r.ayat}" for r in referensi)


def prioritize_history_references_for_followup(chunks, intent: QueryIntent, riwayat_percakapan):
    if not chunks or not riwayat_percakapan:
        return chunks
    if intent.explicit_surah or intent.explicit_ayat is not None:
        return chunks
    if not should_use_history_for_query(intent.normalized_query):
        return chunks

    allowed_keys = extract_allowed_history_reference_keys(riwayat_percakapan)
    if not allowed_keys:
        return chunks
    prioritized = [
        chunk for chunk in chunks
        if f"{normalize_reference_surah_key(chunk.nama_surah)}:{chunk.ayat}" in allowed_keys
    ]
    return prioritized or chunks


def deduplicate_chunks(raw_chunks):
    seen = set()
    unique = []
    for chunk in raw_chunks:
        key = f"{chunk.surah}-{chunk.ayat}"
        if key not in seen:
            seen.add(key)
            unique.append(chunk)
    return unique


def filter_chunks_by_intent(chunks, intent: QueryIntent):
    filtered = chunks
    if intent.explicit_surah:
        allowed_surahs = set(intent.explicit_surahs or [intent.explicit_surah])
        filtered = [c for c in filtered if c.nama_surah in allowed_surahs]
    if intent.explicit_ayat is not None:
        filtered = [c for c in filtered if c.ayat == intent.explicit_ayat]
    return filtered


def balance_multi_surah_chunks(chunks, intent: QueryIntent, top_k: int):
    if len(intent.explicit_surahs) < 2:
        return chunks[:top_k]

    grouped = {name: [] for name in intent.explicit_surahs}
    for chunk in chunks:
        if chunk.nama_surah in grouped:
            grouped[chunk.nama_surah].append(chunk)
    for bucket in grouped.values():
        bucket.sort(key=lambda item: item.score, reverse=True)

    selected = []
    used = set()
    max_rounds = max((len(bucket) for bucket in grouped.values()), default=0)
    for idx in range(max_rounds):
        if len(selected) >= top_k:
            break
        for surah_name in intent.explicit_surahs:
            if len(selected) >= top_k:
                break
            bucket = grouped.get(surah_name, [])
            if idx >= len(bucket):
                continue
            candidate = bucket[idx]
            key = f"{candidate.nama_surah}:{candidate.ayat}"
            if key not in used:
                used.add(key)
                selected.append(candidate)

    if len(selected) < top_k:
        remaining = [chunk for chunk in chunks if f"{chunk.nama_surah}:{chunk.ayat}" not in used]
        remaining.sort(key=lambda item: item.score, reverse=True)
        for chunk in remaining:
            if len(selected) >= top_k:
                break
            selected.append(chunk)
    return selected[:top_k]


def build_system_identity_answer() -> str:
    return (
        "Qur'an RAG adalah asisten tanya jawab khusus domain Al-Qur'an yang "
        "menggunakan pendekatan Retrieval-Augmented Generation (RAG).\n\n"
        "Yang bisa saya bantu:\n"
        "- Menjelaskan ayat, tema, tafsir ringkas, dan keterkaitan antar ayat berdasarkan data yang tersedia.\n"
        "- Menjawab pertanyaan metadata Al-Qur'an yang memang ada dalam konteks sistem.\n"
        "- Melanjutkan diskusi secara kontekstual dalam sesi obrolan yang sama.\n\n"
        "Cakupan dan batasan:\n"
        "- Jawaban dibatasi pada data yang tersedia di basis data sistem (vektor + metadata).\n"
        "- Saya tidak menebak dan tidak menambahkan rujukan baru jika tidak didukung konteks.\n"
        "- Jika data tidak tersedia atau tidak relevan, saya akan menyampaikan keterbatasan secara jujur."
    )


def build_surah_alias_metadata_answer(intent: QueryIntent, pertanyaan: str) -> str:
    surah_label = sanitize_runtime_text(intent.explicit_surah or "surah tersebut")
    normalized_query = normalize_query_text(pertanyaan)
    asks_reference = query_requests_verse_reference(normalized_query) or ("eksplisit" in normalized_query)
    if asks_reference:
        return (
            f"Dalam data sistem yang tersedia saat ini, saya belum menemukan metadata alias "
            f"resmi untuk Surah {surah_label} dan belum menemukan ayat yang secara eksplisit "
            "menyebut nama lain surah tersebut. Karena itu, saya tidak akan menebak atau "
            "memaksakan rujukan yang tidak didukung data sistem."
        )
    return (
        f"Dalam data sistem yang tersedia saat ini, saya belum menemukan metadata alias resmi "
        f"untuk Surah {surah_label}. Karena itu, saya tidak akan menebak nama lainnya."
    )


def build_follow_up(intent: QueryIntent, referensi: list[ReferensiItem] | None = None) -> str:
    refs = referensi or []
    if not refs:
        return ""
    if intent.kind in {
        QueryIntentKind.ASK_SYSTEM_IDENTITY,
        QueryIntentKind.ASK_SURAH_METADATA,
        QueryIntentKind.ASK_ENTITY_ALIAS,
        QueryIntentKind.ASK_QURAN_METADATA,
    }:
        return ""
    lead = refs[0]
    ref_label = f"{lead.surah}:{lead.ayat}"
    if intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK:
        return f"Apakah Anda ingin saya lanjutkan dengan tafsir ringkas dari {ref_label}?"
    if intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH and len(refs) > 1:
        return "Apakah Anda ingin saya lanjutkan dengan perbandingan poin utama antar ayat rujukan ini?"
    return f"Apakah Anda ingin saya lanjutkan dengan ayat terkait lain yang masih satu tema dengan {ref_label}?"


def _extract_grounded_message_snippet(referensi: ReferensiItem) -> str:
    base_text = (referensi.tafsir_wajiz or referensi.terjemahan or "").strip()
    if not base_text:
        return ""
    sentences = re.split(r"(?<=[.!?])\s+", base_text)
    first = next((sentence.strip() for sentence in sentences if sentence.strip()), "")
    snippet = first or base_text
    return clip_text(snippet, 180)


def build_pesan_moral_grounded(
    intent: QueryIntent,
    referensi: list[ReferensiItem] | None = None,
) -> str:
    refs = referensi or []
    if not refs:
        return ""
    if intent.kind in {
        QueryIntentKind.ASK_CONVERSATION_SUMMARY,
        QueryIntentKind.ASK_SYSTEM_IDENTITY,
        QueryIntentKind.ASK_SURAH_METADATA,
        QueryIntentKind.ASK_ENTITY_ALIAS,
        QueryIntentKind.ASK_QURAN_METADATA,
    }:
        return ""
    lead = refs[0]
    snippet = _extract_grounded_message_snippet(lead)
    if not snippet:
        return ""
    return f"Pesan moral (berdasarkan {lead.surah}:{lead.ayat}): {snippet}"


def build_clarification_options(
    intent: QueryIntent,
    referensi: list[ReferensiItem] | None = None,
) -> list[str]:
    refs = referensi or []
    if intent.kind in {
        QueryIntentKind.ASK_CONVERSATION_SUMMARY,
        QueryIntentKind.ASK_SYSTEM_IDENTITY,
        QueryIntentKind.ASK_SURAH_METADATA,
        QueryIntentKind.ASK_ENTITY_ALIAS,
        QueryIntentKind.ASK_QURAN_METADATA,
    }:
        return []

    if not refs:
        return [
            "Perjelas fokus hukum yang ingin dibahas.",
            "Perjelas fokus hikmah dari ayat yang dimaksud.",
            "Perjelas fokus penerapan praktis yang Anda inginkan.",
        ]

    lead = refs[0]
    label = f"{lead.surah}:{lead.ayat}"
    if intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK:
        return [
            f"Fokus tafsir ringkas dari {label}.",
            f"Fokus kaitan {label} dengan ayat tema terkait.",
            f"Fokus penerapan nilai utama dari {label} dalam kondisi saat ini.",
        ]
    if intent.kind == QueryIntentKind.ASK_KISAH:
        return [
            f"Fokus urutan peristiwa utama pada rujukan {label}.",
            f"Fokus hikmah/ibrah yang paling menonjol dari {label}.",
            "Fokus penerapan pelajaran kisah pada kondisi saat ini.",
        ]
    if intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH:
        return [
            "Fokus perbandingan poin utama antar ayat rujukan.",
            "Fokus hikmah utama yang paling relevan untuk pengguna.",
            "Fokus penerapan praktis berdasarkan tafsir rujukan.",
        ]
    return [
        f"Fokus hukum inti berdasarkan rujukan {label}.",
        f"Fokus hikmah utama dari rujukan {label}.",
        "Fokus penerapan praktis yang paling relevan saat ini.",
    ]


def detect_answer_mode(intent: QueryIntent, pertanyaan: str) -> str:
    normalized = normalize_query_text(pertanyaan)
    if intent.kind == QueryIntentKind.ASK_CONVERSATION_SUMMARY:
        return "conversation_summary"
    if intent.kind == QueryIntentKind.ASK_SYSTEM_IDENTITY:
        return "identity"
    if intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH and len(intent.explicit_surahs) >= 2:
        return "multi_surah"
    if intent.kind in {
        QueryIntentKind.ASK_SURAH_METADATA,
        QueryIntentKind.ASK_ENTITY_ALIAS,
        QueryIntentKind.ASK_QURAN_METADATA,
    }:
        return "metadata"
    if "tafsir" in normalized or intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH:
        return "tafsir"
    if intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK:
        return "ayat"
    return "tematik"


def build_referensi(chunks) -> list[ReferensiItem]:
    return [
        ReferensiItem(
            skor_kemiripan=round(c.score, 4),
            surah=c.nama_surah,
            ayat=c.ayat,
            teks_arab=c.teks_arab,
            terjemahan=c.terjemahan,
            transliterasi=c.transliterasi,
            tafsir_wajiz=c.tafsir_wajiz,
            tafsir_tahlili=c.tafsir_tahlili,
        )
        for c in chunks
    ]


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

    if compact:
        return (
            f"Surah {chunk.nama_surah}:{chunk.ayat}\n"
            f"Arab: {clip_text(chunk.teks_arab, limits.max_arabic_chars)}\n"
            f"Terjemahan: {terjemahan}\n"
            f"Tafsir Wajiz: {tafsir_wajiz}\n"
            f"Tafsir Tahlili (dipadatkan): {tafsir_tahlili}"
        )
    return (
        f"Surah {chunk.nama_surah}:{chunk.ayat}\n"
        f"Arab: {clip_text(chunk.teks_arab, limits.max_arabic_chars)}\n"
        f"Transliterasi: {clip_text(chunk.transliterasi, limits.max_transliteration_chars)}\n"
        f"Terjemahan: {terjemahan}\n"
        f"Tafsir Wajiz: {tafsir_wajiz}\n"
        f"Tafsir Tahlili: {tafsir_tahlili}"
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
