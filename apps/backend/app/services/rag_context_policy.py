import re

from app.models.schemas import ReferensiItem
from app.services.query_intent import QueryIntent, QueryIntentKind, normalize_query_text
from app.services.rag_history import should_use_history_for_query
from app.services.rag_references import (
    extract_allowed_history_reference_keys,
    normalize_reference_surah_key,
)
from app.services.surah_utils import resolve_total_ayat


def query_requests_verse_reference(normalized_query: str) -> bool:
    return bool(
        re.search(
            r"\b(ayat|rujukan|dalil|surah\s+berapa|surat\s+berapa|teks\s+arab)\b",
            normalized_query,
        )
    )


def resolve_top_k(intent: QueryIntent, requested_top_k: int) -> int:
    safe_top_k = max(1, min(requested_top_k, 5))
    if intent.explicit_ayat_range:
        return max(safe_top_k, min(len(intent.explicit_ayat_range), 5))
    if intent.kind in {QueryIntentKind.ASK_SYSTEM_IDENTITY, QueryIntentKind.ASK_AYAT_SPESIFIK}:
        return 1
    if intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH:
        if intent.explicit_surah and not intent.explicit_ayat_range and len(intent.explicit_surahs) <= 1:
            total_ayat = resolve_total_ayat(intent.explicit_surah)
            if total_ayat is not None and total_ayat <= 10:
                return max(safe_top_k, total_ayat)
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
    requests_refs = query_requests_verse_reference(normalized)
    if intent.kind in {QueryIntentKind.ASK_CONVERSATION_SUMMARY, QueryIntentKind.ASK_SYSTEM_IDENTITY}:
        return 0
    if intent.explicit_ayat_range:
        return min(len(intent.explicit_ayat_range), 5)

    metadata_intents = {
        QueryIntentKind.ASK_SURAH_METADATA,
        QueryIntentKind.ASK_ENTITY_ALIAS,
        QueryIntentKind.ASK_QURAN_METADATA,
    }
    if intent.kind in metadata_intents and not query_requests_verse_reference(normalized):
        return 0
    if intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK:
        return 1
    if intent.kind == QueryIntentKind.ASK_TEMA:
        return 1 if (requests_refs or should_use_history_for_query(normalized)) else 0
    if intent.kind == QueryIntentKind.ASK_KISAH:
        return 1 if (requests_refs or should_use_history_for_query(normalized)) else 0
    if intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH:
        return 3
    return 1 if requests_refs else 0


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
    if intent.explicit_ayat_range:
        allowed_ayat = set(intent.explicit_ayat_range)
        filtered = [c for c in filtered if c.ayat in allowed_ayat]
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


def _to_unit_interval(score: float) -> float:
    return max(0.0, min(1.0, float(score)))


def _safe_int(value, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def build_referensi(chunks) -> list[ReferensiItem]:
    return [
        ReferensiItem(
            # Tampilkan skor semantic (dense) asli dari retrieval.
            skor_kemiripan=round(_to_unit_interval(getattr(c, "dense_score", c.score)), 4),
            surah=c.nama_surah,
            nomor_surah=_safe_int(getattr(c, "surah", 0), 0),
            ayat=_safe_int(getattr(c, "ayat", 0), 0),
            juz=_safe_int(getattr(c, "juz", 0), 0),
            halaman=_safe_int(getattr(c, "halaman", 0), 0),
            teks_arab=c.teks_arab,
            terjemahan=c.terjemahan,
            transliterasi=c.transliterasi,
            tafsir_wajiz=c.tafsir_wajiz,
            tafsir_tahlili=c.tafsir_tahlili,
            kategori_surah=getattr(c, "kategori_surah", ""),
            arti_surah=getattr(c, "arti_surah", ""),
            catatan_kaki=getattr(c, "catatan_kaki", ""),
        )
        for c in chunks
    ]
