import re
import unicodedata
from enum import Enum
from functools import lru_cache
from typing import Optional

from pydantic import BaseModel, Field
from app.services.surah_utils import (
    detect_surah_from_query as _detect_surah_from_query,
    detect_surahs_from_query as _detect_surahs_from_query,
    resolve_total_ayat,
)


class QueryIntentKind(str, Enum):
    ASK_TAFSIR_SURAH = "ask_tafsir_surah"
    ASK_AYAT_SPESIFIK = "ask_ayat_spesifik"
    ASK_KISAH = "ask_kisah"
    ASK_TEMA = "ask_tema"
    ASK_CONVERSATION_SUMMARY = "ask_conversation_summary"
    ASK_SYSTEM_IDENTITY = "ask_system_identity"
    ASK_SURAH_METADATA = "ask_surah_metadata"
    ASK_ENTITY_ALIAS = "ask_entity_alias"
    ASK_QURAN_METADATA = "ask_quran_metadata"


class QueryIntent(BaseModel):
    kind: QueryIntentKind
    normalized_query: str
    retrieval_query: str
    explicit_surah: Optional[str] = None
    explicit_surahs: list[str] = Field(default_factory=list)
    explicit_ayat: Optional[int] = None
    explicit_ayat_range: list[int] = Field(default_factory=list)
    requested_metadata_fields: list[str] = Field(default_factory=list)
    full_scope_requested: bool = False


def normalize_query_text(text: str) -> str:
    lowered = (text or "").lower().replace("’", "'")
    decomposed = unicodedata.normalize("NFKD", lowered)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    clean = re.sub(r"[^\w\s:']", " ", stripped)
    return re.sub(r"\s+", " ", clean).strip()


def extract_ayat_number(text: str) -> Optional[int]:
    lowered = (text or "").lower()

    # Format umum: "ayat 39", "ayat ke 39", "ayat nomor 39"
    match = re.search(r"\bayat\s*(?:(?:ke|nomor|no)\s*[-:]?\s*)?(\d{1,3})\b", lowered)
    if match:
        number = int(match.group(1))
        return number if 1 <= number <= 286 else None

    # Format ringkas: "ar-rum:39" atau "arrum:39"
    match_colon = re.search(r"\b[a-z'\-\s]{2,}:\s*(\d{1,3})\b", lowered)
    if match_colon:
        number = int(match_colon.group(1))
        return number if 1 <= number <= 286 else None

    return None


def extract_ayat_range(query: str, explicit_surah: Optional[str]) -> list[int]:
    if not query or not explicit_surah:
        return []

    total_ayat = resolve_total_ayat(explicit_surah)
    if total_ayat is None or total_ayat < 1:
        return []

    lowered = (query or "").lower()
    normalized = normalize_query_text(query)
    direct_range_match = re.search(
        r"\bayat\s+(\d{1,3})\s*-\s*(\d{1,3})\b",
        lowered,
    ) or re.search(
        r"\bayat\s+(\d{1,3})\s*(?:-|sampai|sd|s d|s\/d)\s*(\d{1,3})\b",
        normalized,
    )
    if direct_range_match:
        start = int(direct_range_match.group(1))
        end = int(direct_range_match.group(2))
        if start > end:
            start, end = end, start
        start = max(1, min(start, total_ayat))
        end = max(1, min(end, total_ayat))
        return list(range(start, end + 1))

    first_match = re.search(r"\b(\d{1,3})\s+ayat\s+pertama\b", normalized)
    if first_match:
        count = max(1, min(int(first_match.group(1)), total_ayat))
        return list(range(1, count + 1))

    range_match = re.search(r"\b(\d{1,3})\s+ayat\s+terakhir\b", normalized)
    if range_match:
        count = max(1, min(int(range_match.group(1)), total_ayat))
        start = max(1, total_ayat - count + 1)
        return list(range(start, total_ayat + 1))

    if re.search(r"\bayat\s+awal\b", normalized):
        return [1]
    if re.search(r"\bayat\s+terakhir\b", normalized):
        return [total_ayat]
    if re.search(r"\bawal\s+surah\b", normalized):
        return [1]
    if re.search(r"\bakhir\s+surah\b", normalized):
        return [total_ayat]

    return []


def is_greeting_query(query: str) -> bool:
    normalized = normalize_query_text(query)
    if not normalized:
        return False
    return normalized in {
        "halo",
        "hai",
        "hi",
        "assalamualaikum",
        "asalamualaikum",
        "salam",
        "p",
    }


def is_gratitude_query(query: str) -> bool:
    normalized = normalize_query_text(query)
    if not normalized:
        return False
    return normalized in {
        "terima kasih",
        "makasih",
        "makasih ya",
        "thanks",
        "thank you",
        "syukran",
    }


def is_acknowledgement_query(query: str) -> bool:
    normalized = normalize_query_text(query)
    if not normalized:
        return False
    return normalized in {
        "ok",
        "oke",
        "baik",
        "siap",
        "sip",
        "ya",
        "yap",
    }


def is_help_query(query: str) -> bool:
    normalized = normalize_query_text(query)
    if not normalized:
        return False
    return bool(
        re.search(
            r"\b(bantu saya|tolong bantu|contoh pertanyaan|apa yang bisa kamu bantu|"
            r"bisa bantu apa|cara pakai|bagaimana cara bertanya|menu bantuan)\b",
            normalized,
        )
    )


def is_context_dependent_followup(query: str) -> bool:
    normalized = normalize_query_text(query)
    if not normalized:
        return False
    return bool(
        re.search(
            r"\b(lanjutkan|jelaskan lagi|teruskan|yang terakhir|ayatnya|surahnya|"
            r"maksudnya|bagaimana penerapannya|apa hikmahnya|ringkasnya|lebih detail)\b",
            normalized,
        )
    )


def is_strong_out_of_domain_query(query: str) -> bool:
    normalized = normalize_query_text(query)
    if not normalized:
        return False

    quran_domain_signals = (
        "quran", "surah", "surat", "ayat", "tafsir", "nabi", "rasul",
        "riba", "zakat", "sabar", "shalat", "puasa", "tauhid", "akhirat",
        "doa", "iman", "musa", "ibrahim", "ikhlas", "falaq", "nas",
    )
    if any(re.search(rf"\b{re.escape(signal)}\b", normalized) for signal in quran_domain_signals):
        return False

    ood_patterns = (
        r"\bpython\b",
        r"\bweb\s+scraping\b",
        r"\bprogram\b",
        r"\bcoding\b",
        r"\bhtml\b",
        r"\bjavascript\b",
        r"\bpresiden\b",
        r"\bindonesia\b",
        r"\bibu\s+kota\b",
        r"\bmatematika\b",
        r"\bfisika\b",
        r"\bkimia\b",
        r"\bresep\b",
        r"\bcuaca\b",
        r"\bsaham\b",
        r"\bpolitik\b",
    )
    return any(re.search(pattern, normalized) for pattern in ood_patterns)


def _contains_tafsir_signal(normalized: str) -> bool:
    return bool(re.search(r"\btafsir\b", normalized))


def _contains_story_signal(normalized: str) -> bool:
    return bool(re.search(r"\b(nabi|rasul|kisah)\b", normalized))


def _contains_alias_signal(normalized: str) -> bool:
    return bool(
        re.search(
            r"\b(nama\s+lain|alias|julukan|sebutan\s+lain|disebut\s+juga|gelar)\b",
            normalized,
        )
    )


def _contains_full_scope_signal(normalized: str) -> bool:
    return bool(
        re.search(
            r"\b(lengkap|keseluruhan|seluruh|semua\s+ayat|per\s+ayat|full)\b",
            normalized,
        )
    )


def _contains_summary_signal(normalized: str) -> bool:
    return bool(
        re.search(
            r"\b(ringkas(?:kan)?|rangkuman|simpulkan|summary|resume|rekap)\b",
            normalized,
        )
    )


def _contains_system_identity_signal(normalized: str) -> bool:
    return bool(
        re.search(
            r"\b(siapa\s+kamu|apa\s+itu\s+qur[' ]?an\s+rag|identitas\s+sistem|"
            r"kamu\s+bisa\s+apa|fitur(?:nya)?\s+apa|fungsi(?:nya)?\s+apa|"
            r"kegunaan(?:nya)?\s+apa|cakupan(?:nya)?\s+apa|apa\s+yang\s+bisa\s+kamu\s+bantu)\b",
            normalized,
        )
    )


def _extract_requested_metadata_fields(normalized: str) -> list[str]:
    metadata_signals: dict[str, tuple[str, ...]] = {
        # Hindari sinyal terlalu generik seperti "surah"/"ayat" tunggal
        # agar query tematik multi-surah tidak salah diklasifikasi metadata.
        "surah": (
            "nama surah",
            "nama surat",
            "nomor surah",
            "nomor surat",
            "surah ke berapa",
            "surat ke berapa",
            "berapa nomor surah",
            "berapa nomor surat",
            "nomor berapa",
        ),
        "ayat": ("nomor ayat", "ayatnya"),
        "juz": ("juz", "juz ke"),
        "halaman": ("halaman", "page"),
        "arti_surah": ("arti surah", "makna surah", "arti surat"),
        "kategori_surah": ("makkiyah", "madaniyah", "kategori surah"),
        "jumlah_ayat": ("jumlah ayat", "berapa ayat", "total ayat", "jumlah ayatnya"),
        "transliterasi": ("transliterasi", "latin"),
        "terjemahan": ("terjemahan", "terjemah"),
        "catatan_kaki": ("catatan kaki", "footnote"),
        "tafsir_wajiz": ("tafsir wajiz",),
        "tafsir_tahlili": ("tafsir tahlili",),
    }

    found_fields: list[str] = []
    for field_name, signals in metadata_signals.items():
        if any(re.search(rf"\b{re.escape(signal)}\b", normalized) for signal in signals):
            found_fields.append(field_name)

    return found_fields


def _build_retrieval_query(normalized: str, explicit_surah: Optional[str], explicit_ayat: Optional[int]) -> str:
    base = normalized.strip()
    if explicit_surah and explicit_ayat is not None:
        return f"{base} surah {explicit_surah} ayat {explicit_ayat}".strip()
    return base


def detect_surahs_from_query(query: str) -> list[str]:
    return _detect_surahs_from_query(query)


@lru_cache(maxsize=2048)
def classify_query_intent(query: str) -> QueryIntent:
    normalized = normalize_query_text(query)
    explicit_surahs = detect_surahs_from_query(query)
    explicit_surah = explicit_surahs[0] if explicit_surahs else None
    explicit_ayat = extract_ayat_number(query)
    explicit_ayat_range = extract_ayat_range(query, explicit_surah)
    if len(explicit_ayat_range) > 1:
        explicit_ayat = None
    elif explicit_ayat is None and len(explicit_ayat_range) == 1:
        explicit_ayat = explicit_ayat_range[0]
    has_alias_signal = _contains_alias_signal(normalized)
    has_full_scope_signal = _contains_full_scope_signal(normalized)
    has_summary_signal = _contains_summary_signal(normalized)
    has_identity_signal = _contains_system_identity_signal(normalized)
    requested_metadata_fields = _extract_requested_metadata_fields(normalized)

    if has_identity_signal and not explicit_surah and explicit_ayat is None:
        kind = QueryIntentKind.ASK_SYSTEM_IDENTITY
    elif has_summary_signal and not explicit_surah and explicit_ayat is None:
        kind = QueryIntentKind.ASK_CONVERSATION_SUMMARY
    elif explicit_surah and explicit_ayat is not None:
        kind = QueryIntentKind.ASK_AYAT_SPESIFIK
    elif has_alias_signal and explicit_surah:
        kind = QueryIntentKind.ASK_SURAH_METADATA
    elif has_alias_signal and _contains_story_signal(normalized):
        kind = QueryIntentKind.ASK_ENTITY_ALIAS
    elif requested_metadata_fields and not _contains_tafsir_signal(normalized):
        kind = QueryIntentKind.ASK_QURAN_METADATA
    elif _contains_tafsir_signal(normalized) and explicit_surah:
        kind = QueryIntentKind.ASK_TAFSIR_SURAH
    elif explicit_surah and (len(explicit_surahs) > 1 or has_full_scope_signal):
        kind = QueryIntentKind.ASK_TAFSIR_SURAH
    elif _contains_story_signal(normalized):
        kind = QueryIntentKind.ASK_KISAH
    elif explicit_surah:
        kind = QueryIntentKind.ASK_TAFSIR_SURAH
    else:
        kind = QueryIntentKind.ASK_TEMA

    retrieval_query = _build_retrieval_query(normalized, explicit_surah, explicit_ayat)

    # Untuk query kisah, hindari hard filter agar retrieval tetap menemukan
    # ayat lintas-surah yang relevan secara semantik.
    if kind == QueryIntentKind.ASK_KISAH:
        explicit_surah = None
        explicit_surahs = []
        explicit_ayat = None

    return QueryIntent(
        kind=kind,
        normalized_query=normalized,
        retrieval_query=retrieval_query,
        explicit_surah=explicit_surah,
        explicit_surahs=explicit_surahs,
        explicit_ayat=explicit_ayat,
        explicit_ayat_range=explicit_ayat_range,
        requested_metadata_fields=requested_metadata_fields,
        full_scope_requested=has_full_scope_signal or len(explicit_ayat_range) > 1,
    )


def detect_surah_from_query(query: str) -> Optional[str]:
    return _detect_surah_from_query(query)
