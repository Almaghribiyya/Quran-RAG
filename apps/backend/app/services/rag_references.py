import re

from app.models.schemas import ReferensiItem
from app.services.query_intent import QueryIntent, QueryIntentKind, normalize_query_text
from app.services.surah_utils import detect_surah_from_query


def _looks_like_no_answer(text: str) -> bool:
    normalized = normalize_query_text(text or "")
    no_answer_markers = (
        "tidak menemukan ayat",
        "tidak menemukan rujukan ayat",
        "belum menemukan rujukan ayat",
        "belum memiliki data ayat",
        "belum menemukan penjelasan spesifik",
        "di luar domain",
        "silakan coba kata kunci lain",
        "mohon maaf, saya tidak menemukan ayat",
    )
    return any(marker in normalized for marker in no_answer_markers)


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
        surah_pattern = re.escape(surah_key).replace(r"\ ", r"\\s+")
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
    allowed = [f"{ref.surah}:{ref.ayat}" for ref in referensi if answer_mentions_reference(jawaban, ref)]
    if intent.explicit_ayat_range:
        allowed = [f"{ref.surah}:{ref.ayat}" for ref in referensi[: min(5, len(referensi))]]
    elif intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK and allowed:
        allowed = allowed[:1]
    elif intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH and len(intent.explicit_surahs) >= 2 and len(allowed) < 2:
        allowed = [f"{ref.surah}:{ref.ayat}" for ref in referensi[: min(3, len(referensi))]]
    elif intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH and (intent.full_scope_requested or not allowed):
        allowed = [f"{ref.surah}:{ref.ayat}" for ref in referensi[: min(3, len(referensi))]]
    elif intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK and not allowed:
        allowed = [f"{referensi[0].surah}:{referensi[0].ayat}"]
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
    matched = [ref for ref in referensi if answer_mentions_reference(jawaban, ref)]
    if intent.explicit_ayat_range:
        return referensi[: min(5, len(referensi))]
    if intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK:
        return (matched or referensi)[:1]
    if intent.kind == QueryIntentKind.ASK_TEMA:
        source = matched if matched else referensi[:1]
        return source[: min(3, len(source))]
    if intent.kind == QueryIntentKind.ASK_KISAH:
        source = matched if matched else referensi
        return source[: min(3, len(source))]
    if intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH and len(intent.explicit_surahs) >= 2:
        source = matched if len(matched) >= 2 else referensi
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
        source = referensi if intent.full_scope_requested or not matched else matched
        return source[: min(3, len(source))]
    return matched or referensi[:1]
