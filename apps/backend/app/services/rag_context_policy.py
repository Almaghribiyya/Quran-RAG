import re

from app.models.schemas import ReferensiItem
from app.services.query_intent import QueryIntent, QueryIntentKind, normalize_query_text
from app.services.rag_history import should_use_history_for_query
from app.services.rag_references import (
    extract_allowed_history_reference_keys,
    normalize_reference_surah_key,
)
from app.services.surah_utils import resolve_total_ayat

_REFERENCE_SELECTION_STOPWORDS = {
    "apa",
    "bagaimana",
    "mengapa",
    "kenapa",
    "jelaskan",
    "tolong",
    "tentang",
    "dalam",
    "yang",
    "dan",
    "atau",
    "untuk",
    "dengan",
    "menurut",
    "pada",
    "itu",
    "ini",
    "al",
    "quran",
    "alquran",
    "surah",
    "surat",
    "ayat",
    "rujukan",
    "referensi",
    "kartu",
    "hukum",
    "tema",
    "tafsir",
    "kisah",
    "ringkas",
    "maksud",
    "pandangan",
}

_NUMBER_WORDS = {
    "satu": 1,
    "dua": 2,
    "tiga": 3,
    "empat": 4,
    "lima": 5,
}

_REFERENCE_TOPIC_PATTERNS: dict[str, str] = {
    "riba": r"\b(riba|bunga|ribawi)\b",
    "mencuri": r"\b(mencuri|pencuri|pencurian|curi|maling|potong)\b",
    "orang_tua": r"\b(orang tua|kedua orang tua|orang tuamu|ibu bapak|ayah ibu|walidain|ayah|ibu)\b",
    "durhaka_orang_tua": (
        r"\b(durhaka|berbakti|berbuat baik|berkata ah|berkata mulia|"
        r"lemah lembut|sayangilah keduanya|membangkang|membentak)\b"
    ),
}


def query_requests_verse_reference(normalized_query: str) -> bool:
    return bool(
        re.search(
            r"\b(ayat|rujukan|referensi|dalil|surah\s+berapa|surat\s+berapa|teks\s+arab)\b",
            normalized_query,
        )
    )


def extract_requested_reference_count(normalized_query: str) -> int | None:
    if not normalized_query:
        return None
    match = re.search(
        r"\b(\d{1,2})\s+(?:ayat|rujukan|referensi|kartu)\b",
        normalized_query,
    )
    if match:
        return max(1, min(int(match.group(1)), 5))
    for word, value in _NUMBER_WORDS.items():
        if re.search(rf"\b{word}\s+(?:ayat|rujukan|referensi|kartu)\b", normalized_query):
            return value
    return None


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
    requested_count = extract_requested_reference_count(normalized)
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
    if requested_count is not None:
        return requested_count
    if intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK:
        return 1
    if intent.kind == QueryIntentKind.ASK_TEMA:
        return 3
    if intent.kind == QueryIntentKind.ASK_KISAH:
        return 3
    if intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH:
        return 3
    return 1 if requests_refs else 0


def _tokenize_reference_selection_text(text: str) -> set[str]:
    normalized = normalize_query_text(text or "")
    if not normalized:
        return set()
    tokens = set(re.findall(r"[a-z0-9']{3,}", normalized))
    return {token for token in tokens if token not in _REFERENCE_SELECTION_STOPWORDS}


def _reference_selection_text(ref: ReferensiItem) -> str:
    return " ".join(
        part
        for part in (
            ref.surah,
            ref.terjemahan,
            ref.tafsir_wajiz,
            ref.tafsir_tahlili[:240] if ref.tafsir_tahlili else "",
            ref.catatan_kaki,
        )
        if part
    )


def _reference_topic_patterns_for_query(normalized_query: str) -> list[str]:
    patterns: list[str] = []
    query = normalized_query or ""
    if re.search(r"\briba\b", query):
        patterns.append(_REFERENCE_TOPIC_PATTERNS["riba"])
    if re.search(r"\b(mencuri|pencuri|curi|maling)\b", query):
        patterns.append(_REFERENCE_TOPIC_PATTERNS["mencuri"])
    if re.search(r"\b(orang tua|ayah|ibu|walidain|kedua orang tua)\b", query):
        patterns.append(_REFERENCE_TOPIC_PATTERNS["orang_tua"])
    if (
        re.search(r"\b(orang tua|ayah|ibu|walidain|kedua orang tua)\b", query)
        and re.search(r"\b(durhaka|membangkang|membentak|menyakiti|ah)\b", query)
    ):
        patterns.append(_REFERENCE_TOPIC_PATTERNS["durhaka_orang_tua"])
    return patterns


def _select_coherent_reference_cluster(
    pertanyaan: str,
    referensi: list[ReferensiItem],
    ref_limit: int,
) -> list[ReferensiItem]:
    if not referensi or ref_limit <= 0:
        return []
    if len(referensi) <= ref_limit:
        return referensi[:ref_limit]

    query_tokens = _tokenize_reference_selection_text(pertanyaan)
    query_patterns = _reference_topic_patterns_for_query(normalize_query_text(pertanyaan))
    lead = referensi[0]
    lead_tokens = _tokenize_reference_selection_text(_reference_selection_text(lead))

    scored: list[tuple[tuple[float, float, float, float, float], ReferensiItem]] = []
    for idx, ref in enumerate(referensi):
        ref_text = _reference_selection_text(ref)
        ref_tokens = _tokenize_reference_selection_text(ref_text)
        query_overlap = len(ref_tokens & query_tokens)
        lead_overlap = len(ref_tokens & lead_tokens)
        pattern_hits = sum(
            1 for pattern in query_patterns if re.search(pattern, ref_text, flags=re.IGNORECASE)
        )
        same_surah = 1.0 if ref.surah == lead.surah else 0.0
        score = float(ref.skor_kemiripan or 0.0)
        rank = (
            (pattern_hits * 2) + query_overlap + lead_overlap + same_surah,
            pattern_hits,
            query_overlap,
            same_surah,
            score - (idx * 0.0001)
        )
        scored.append((rank, ref))

    scored.sort(key=lambda item: item[0], reverse=True)
    selected: list[ReferensiItem] = []
    seen: set[str] = set()
    for _, ref in scored:
        key = f"{normalize_reference_surah_key(ref.surah)}:{ref.ayat}"
        if key in seen:
            continue
        selected.append(ref)
        seen.add(key)
        if len(selected) >= ref_limit:
            break
    return selected[:ref_limit]


def select_user_references(
    intent: QueryIntent,
    pertanyaan: str,
    referensi: list[ReferensiItem],
) -> list[ReferensiItem]:
    if not referensi:
        return []
    ref_limit = resolve_user_reference_limit(intent, pertanyaan)
    if ref_limit <= 0:
        return []
    if intent.kind in {
        QueryIntentKind.ASK_TEMA,
        QueryIntentKind.ASK_KISAH,
        QueryIntentKind.ASK_TAFSIR_SURAH,
    }:
        return _select_coherent_reference_cluster(pertanyaan, referensi, ref_limit)
    return referensi[:ref_limit]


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
