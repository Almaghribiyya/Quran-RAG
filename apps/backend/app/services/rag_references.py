import re

from app.models.schemas import ReferensiItem
from app.services.query_intent import QueryIntent, QueryIntentKind, normalize_query_text
from app.services.surah_utils import detect_surah_from_query


def _looks_like_no_answer(text: str) -> bool:
    raw_normalized = re.sub(r"\s+", " ", (text or "").lower()).strip()
    normalized = normalize_query_text(text or "")
    no_answer_markers = (
        # --- PENOLAKAN KARENA DATA TIDAK ADA ---
        "tidak menemukan ayat", "tidak menemukan ayat dalam sumber", "saya tidak menemukan ayat",
        "mohon maaf, saya tidak menemukan ayat", "tidak ada ayat yang secara spesifik",
        "belum menemukan penjelasan spesifik", "tidak ada penjelasan spesifik",
        "belum memiliki data ayat", "belum menemukan rujukan ayat", "tidak menemukan referensi",
        "tidak memiliki data mengenai", "tidak memiliki informasi", "tidak ada informasi spesifik",
        "teks yang diberikan tidak memuat", "konteks tidak menyebutkan", "rujukan tidak membahas",
        "tidak tercantum dalam referensi", "tidak ada dalam data sistem", "belum ada rujukan",
        
        # --- PENOLAKAN KARENA OUT-OF-DOMAIN (OOD) ---
        "di luar domain", "di luar jangkauan", "tidak relevan dengan", "tidak ada kaitan",
        "fokus saya adalah membantu pembahasan terkait al quran", "fokus pembahasan al quran",
        "sebagai asisten al", "sebagai asisten tanya", "saya adalah asisten",
        "saya hanya dapat menjawab berdasarkan", "saya tidak dapat menjawab pertanyaan di luar",
        "hanya berfokus pada al-qur'an", "bukan merupakan kewenangan saya",
        
        # --- PENOLAKAN KARENA AMBIGUITAS/SKOR RENDAH ---
        "silakan coba kata kunci lain", "belum menemukan rujukan ayat yang cukup",
        "kurang cukup untuk menjawab", "informasi terbatas", "tidak memadai untuk menjawab",
        "mohon perjelas pertanyaan", "maaf, pertanyaan Anda kurang spesifik",
    )
    if any(marker in normalized or marker in raw_normalized for marker in no_answer_markers):
        return True
    return bool(
        re.search(
            r"\btidak\s+\w*\s*penjelasan\s+spesifik\b",
            raw_normalized,
        )
    )


def normalize_reference_surah_key(surah_name: str) -> str:
    return normalize_query_text(surah_name).replace("'", "").strip()


def extract_reference_keys_from_text(text: str) -> set[str]:
    if not text:
        return set()
    normalized_text = normalize_query_text(text)
    keys: set[str] = set()
    patterns = (
        r"\bsurah\s+([a-z][a-z']*(?:[\-\s][a-z][a-z']*){0,4})\s+ayat\s+(\d{1,3})\b",
        r"\bsurah\s+([a-z][a-z']*(?:[\-\s][a-z][a-z']*){0,4})\s+(\d{1,3})\b",
        r"\bsurah\s+([a-z][a-z']*(?:[\-\s][a-z][a-z']*){0,4})\s+\d{1,3}\s*:\s*(\d{1,3})\b",
        r"\b([a-z][a-z']*(?:[\-\s][a-z][a-z']*){0,4})\s+ayat\s+(\d{1,3})\b",
        r"\b([a-z][a-z']*(?:[\-\s][a-z][a-z']*){0,4})\s+\d{1,3}\s*:\s*(\d{1,3})\b",
        r"\b([a-z][a-z']*(?:[\-\s][a-z][a-z']*){0,3})\s*:\s*(\d{1,3})\b",
    )
    for pattern in patterns:
        for surah_name, ayat in re.findall(pattern, normalized_text):
            canonical_surah = detect_surah_from_query(surah_name)
            if canonical_surah:
                keys.add(f"{normalize_reference_surah_key(canonical_surah)}:{ayat}")
    return keys


def answer_mentions_reference(answer_text: str, ref: ReferensiItem) -> bool:
    mentioned = extract_reference_keys_from_text(answer_text or "")
    ref_key = f"{normalize_reference_surah_key(ref.surah)}:{ref.ayat}"
    return ref_key in mentioned


def _sort_references_by_relevance(
    referensi: list[ReferensiItem],
) -> list[ReferensiItem]:
    return sorted(
        referensi,
        key=lambda ref: float(getattr(ref, "skor_kemiripan", 0.0) or 0.0),
        reverse=True,
    )


def extract_allowed_history_reference_keys(riwayat_percakapan) -> set[str]:
    allowed: set[str] = set()
    for item in riwayat_percakapan or []:
        konten = (getattr(item, "konten", "") or "").strip()
        if konten:
            allowed.update(extract_reference_keys_from_text(konten))
    return allowed


def remove_unsupported_reference_mentions(text: str, unsupported: set[str]) -> str:
    if not text or not unsupported:
        return text

    cleaned = text
    for key in unsupported:
        surah_key, ayat = key.split(":", 1)
        # Mengizinkan variasi spasi/tanda hubung/apostrof pada nama surah.
        surah_tokens = [token for token in surah_key.split() if token]
        if not surah_tokens:
            continue
        surah_pattern = r"[\s\-']+".join(re.escape(token) for token in surah_tokens)
        patterns = (
            rf"\b{surah_pattern}\s*:\s*{re.escape(ayat)}\b",
            rf"\bsurah\s+{surah_pattern}\s+ayat\s+{re.escape(ayat)}\b",
            rf"\b(?:surah\s+)?{surah_pattern}\s*\(\s*\d{{1,3}}\s*:\s*{re.escape(ayat)}\s*\)\b",
            rf"\b(?:surah\s+)?{surah_pattern}\s+\d{{1,3}}\s*:\s*{re.escape(ayat)}\b",
            rf"\b(?:surah\s+)?{surah_pattern}\s+{re.escape(ayat)}\b",
        )
        for pattern in patterns:
            cleaned = re.sub(
                rf"(?im)^[ \t]*(?:[-*]|\d+\.)\s*.*{pattern}.*(?:\n|$)",
                "",
                cleaned,
            )
            cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)

    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = re.sub(r"(?im)^[ \t]*(?:[-*]|\d+\.)\s*(?:$|\n)", "", cleaned)
    return cleaned.strip()


def validate_summary_claims_against_history(summary_text: str, riwayat_percakapan) -> str:
    mentioned = extract_reference_keys_from_text(summary_text)
    if not mentioned:
        return summary_text
    allowed = extract_allowed_history_reference_keys(riwayat_percakapan)
    unsupported = {key for key in mentioned if key not in allowed}
    return remove_unsupported_reference_mentions(summary_text, unsupported)


def validate_answer_claims_against_references(
    answer_text: str,
    referensi: list[ReferensiItem],
    riwayat_percakapan=None,
) -> str:
    mentioned = extract_reference_keys_from_text(answer_text)
    if not mentioned:
        return answer_text
    allowed = extract_allowed_history_reference_keys(riwayat_percakapan)
    for ref in referensi or []:
        allowed.add(f"{normalize_reference_surah_key(ref.surah)}:{ref.ayat}")
    
    unsupported = {key for key in mentioned if key not in allowed}
    return remove_unsupported_reference_mentions(answer_text, unsupported)


def align_answer_citations(jawaban: str, referensi: list[ReferensiItem], intent: QueryIntent) -> str:
    if not referensi:
        return jawaban
    if _looks_like_no_answer(jawaban):
        return jawaban
    referensi_sorted = _sort_references_by_relevance(referensi)
    allowed = [f"{ref.surah}:{ref.ayat}" for ref in referensi_sorted if answer_mentions_reference(jawaban, ref)]
    if intent.explicit_ayat_range:
        allowed = [f"{ref.surah}:{ref.ayat}" for ref in referensi_sorted[: min(5, len(referensi_sorted))]]
    elif intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK and allowed:
        allowed = allowed[:1]
    elif intent.kind in {
        QueryIntentKind.ASK_TEMA,
        QueryIntentKind.ASK_KISAH,
        QueryIntentKind.ASK_TAFSIR_SURAH,
    } and not allowed:
        return jawaban
    elif intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK and not allowed:
        allowed = [f"{referensi_sorted[0].surah}:{referensi_sorted[0].ayat}"]
    elif not allowed:
        return jawaban

    footer = "\n\n**Rujukan ayat:**\n" + "\n".join(f"- {ref}" for ref in allowed)
    if "rujukan ayat" not in jawaban.lower():
        return jawaban.rstrip() + footer

    marker = re.search(
        r"(?:^|\n)\s*(?:\*\*\s*)?rujukan\s+ayat\s*:\s*(?:\*\*)?\s*(?:\n|$)",
        jawaban,
        flags=re.IGNORECASE,
    )
    if marker:
        return jawaban[: marker.start()].rstrip() + footer
    return jawaban.rstrip() + footer


def select_answer_aligned_references(
    jawaban: str,
    referensi: list[ReferensiItem],
    intent: QueryIntent,
) -> list[ReferensiItem]:
    if not referensi:
        return []
    if _looks_like_no_answer(jawaban):
        return []
    referensi_sorted = _sort_references_by_relevance(referensi)
    matched = [ref for ref in referensi_sorted if answer_mentions_reference(jawaban, ref)]
    if intent.explicit_ayat_range:
        return referensi_sorted[: min(5, len(referensi_sorted))]
    if intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK:
        return (matched or referensi_sorted)[:1]
    if intent.kind in {QueryIntentKind.ASK_TEMA, QueryIntentKind.ASK_KISAH}:
        return matched[: min(3, len(matched))]
    if intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH and len(intent.explicit_surahs) >= 2:
        if len(matched) < 2:
            return matched[: min(3, len(matched))]
        source = matched
        selected: list[ReferensiItem] = []
        seen_surahs: set[str] = set()
        for ref in source:
            if ref.surah not in seen_surahs:
                selected.append(ref)
                seen_surahs.add(ref.surah)
            if len(selected) >= min(3, len(intent.explicit_surahs)):
                break
        if len(selected) < min(3, len(source)):
            for ref in source:
                if ref not in selected:
                    selected.append(ref)
                if len(selected) >= min(3, len(source)):
                    break
        return selected[: min(3, len(selected))]
    if intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH:
        return matched[: min(3, len(matched))]
    return matched or referensi_sorted[:1]
