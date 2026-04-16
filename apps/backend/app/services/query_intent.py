import re
import unicodedata
from enum import Enum
from functools import lru_cache
from typing import Optional

from pydantic import BaseModel


class QueryIntentKind(str, Enum):
    ASK_TAFSIR_SURAH = "ask_tafsir_surah"
    ASK_AYAT_SPESIFIK = "ask_ayat_spesifik"
    ASK_KISAH = "ask_kisah"
    ASK_TEMA = "ask_tema"


class QueryIntent(BaseModel):
    kind: QueryIntentKind
    normalized_query: str
    retrieval_query: str
    explicit_surah: Optional[str] = None
    explicit_ayat: Optional[int] = None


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


def _contains_tafsir_signal(normalized: str) -> bool:
    return bool(re.search(r"\btafsir\b", normalized))


def _contains_story_signal(normalized: str) -> bool:
    return bool(re.search(r"\b(nabi|rasul|kisah)\b", normalized))


def _build_retrieval_query(normalized: str, explicit_surah: Optional[str], explicit_ayat: Optional[int]) -> str:
    base = normalized.strip()
    if explicit_surah and explicit_ayat is not None:
        return f"{base} surah {explicit_surah} ayat {explicit_ayat}".strip()
    return base


@lru_cache(maxsize=2048)
def classify_query_intent(query: str) -> QueryIntent:
    normalized = normalize_query_text(query)
    explicit_surah = detect_surah_from_query(query)
    explicit_ayat = extract_ayat_number(query)

    if explicit_surah and explicit_ayat is not None:
        kind = QueryIntentKind.ASK_AYAT_SPESIFIK
    elif _contains_tafsir_signal(normalized) and explicit_surah:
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
        explicit_ayat = None

    return QueryIntent(
        kind=kind,
        normalized_query=normalized,
        retrieval_query=retrieval_query,
        explicit_surah=explicit_surah,
        explicit_ayat=explicit_ayat,
    )


def detect_surah_from_query(query: str) -> Optional[str]:
    from app.services.embedding_service import detect_surah_from_query as _detect

    return _detect(query)