import re
import unicodedata
from enum import Enum
from functools import lru_cache
from typing import Optional

from pydantic import BaseModel


class QueryIntentKind(str, Enum):
    OFF_DOMAIN = "off_domain"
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


_OFF_DOMAIN_TERMS = {
    "python", "javascript", "java", "web scraping", "scraping", "pemrograman",
    "coding", "algoritma", "matematika", "integral", "turunan", "statistika",
    "fisika", "relativitas", "einstein", "kimia", "biologi",
    "resep", "memasak", "nasi goreng", "kuliner", "bola", "sepakbola",
    "film", "drama", "artis", "politik praktis", "pemilu",
}

_STORY_CUE_TOKENS = {
    "kisah", "nabi", "rasul", "peristiwa", "cerita", "sejarah", "kejadian",
    "ditelan", "perang", "hijrah", "mukjizat", "azab", "kaum", "umat",
}

_TAFSIR_CUE_TOKENS = {
    "tafsir", "makna", "arti", "kandungan", "penjelasan", "jelaskan",
}

_THEME_CUE_TOKENS = {
    "tentang", "hukum", "hikmah", "pelajaran", "makna", "tema",
}

_EXPANSION_STOPWORDS = {
    "apa", "siapa", "bagaimana", "kenapa", "mengapa", "jelaskan", "tolong",
    "tentang", "dalam", "dan", "yang", "di", "ke", "dari", "untuk",
    "pada", "ada", "kah", "ya", "itu", "ini", "para", "semua",
    "quran", "al", "surah", "surat", "ayat", "tafsir",
}

_GENERIC_STORY_ANCHOR = "kisah dan peristiwa dalam al quran tafsir kemenag"

_INTENT_SIGNAL_TERMS: dict[QueryIntentKind, set[str]] = {
    QueryIntentKind.OFF_DOMAIN: _OFF_DOMAIN_TERMS,
    QueryIntentKind.ASK_KISAH: _STORY_CUE_TOKENS,
    QueryIntentKind.ASK_TAFSIR_SURAH: _TAFSIR_CUE_TOKENS,
    QueryIntentKind.ASK_TEMA: _THEME_CUE_TOKENS,
}


def normalize_query_text(text: str) -> str:
    lowered = (text or "").lower().replace("’", "'")
    decomposed = unicodedata.normalize("NFKD", lowered)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    clean = re.sub(r"[^\w\s']", " ", stripped)
    return re.sub(r"\s+", " ", clean).strip()


def extract_ayat_number(text: str) -> Optional[int]:
    lowered = (text or "").lower()
    match = re.search(r"\bayat\s*(?:(?:ke|nomor|no)\s*[-:]?\s*)?(\d{1,3})\b", lowered)
    if not match:
        return None
    number = int(match.group(1))
    return number if 1 <= number <= 286 else None


def _build_generic_story_expansion(normalized_query: str) -> str:
    tokens: list[str] = []
    for token in normalized_query.split():
        if len(token) < 3:
            continue
        if token in _EXPANSION_STOPWORDS:
            continue
        tokens.append(token)

    unique_tokens = list(dict.fromkeys(tokens))

    named_focus: list[str] = []
    for pattern in [
        r"\bnabi\s+[a-z']+",
        r"\brasul\s+[a-z']+",
        r"\bkaum\s+[a-z']+",
        r"\bperang\s+[a-z']+",
    ]:
        named_focus.extend(match.group(0) for match in re.finditer(pattern, normalized_query))

    unique_focus = list(dict.fromkeys(named_focus))

    targeted_hints: list[str] = []
    if (
        ("ditelan" in normalized_query and "ikan" in normalized_query)
        or "perut ikan" in normalized_query
        or "ikan besar" in normalized_query
    ):
        targeted_hints.append("nabi yunus surah yunus as saffat al anbiya")

    if not unique_tokens and not unique_focus and not targeted_hints:
        return f"{_GENERIC_STORY_ANCHOR} kisah para nabi"

    focus_parts: list[str] = []
    if unique_focus:
        focus_parts.append(" ".join(unique_focus[:4]))
    if unique_tokens:
        focus_parts.append(" ".join(unique_tokens[:10]))
    if targeted_hints:
        focus_parts.append(" ".join(targeted_hints))

    return f"{_GENERIC_STORY_ANCHOR} {' '.join(focus_parts)}".strip()


def _compose_weighted_query(base_query: str, expansion: str) -> str:
    """Bangun query retrieval dengan bobot ringan tanpa repetisi berlebih.

    Strategi:
    - Base query selalu dipertahankan utuh sebagai sinyal utama.
    - Expansion dibersihkan, deduplikasi token, dan dipotong agar tidak mendominasi.
    """
    base = (base_query or "").strip()
    if not expansion:
        return base

    exp_tokens = [token for token in expansion.split() if token]
    unique_exp_tokens = list(dict.fromkeys(exp_tokens))
    weighted_expansion = " ".join(unique_exp_tokens[:16])

    if not weighted_expansion:
        return base
    if not base:
        return weighted_expansion
    return f"{base} {weighted_expansion}".strip()


def _score_intent_signals(normalized_query: str) -> dict[QueryIntentKind, float]:
    scores: dict[QueryIntentKind, float] = {
        QueryIntentKind.OFF_DOMAIN: 0.0,
        QueryIntentKind.ASK_TAFSIR_SURAH: 0.0,
        QueryIntentKind.ASK_KISAH: 0.0,
        QueryIntentKind.ASK_TEMA: 0.0,
    }

    for kind, terms in _INTENT_SIGNAL_TERMS.items():
        for term in terms:
            if term in normalized_query:
                scores[kind] += 1.0

    if re.search(r"\bnabi\s+[a-z']+", normalized_query):
        scores[QueryIntentKind.ASK_KISAH] += 2.0
    if re.search(r"\brasul\s+[a-z']+", normalized_query):
        scores[QueryIntentKind.ASK_KISAH] += 2.0
    if re.search(r"\bsurah\s+[a-z']+", normalized_query) or re.search(r"\bsurat\s+[a-z']+", normalized_query):
        scores[QueryIntentKind.ASK_TAFSIR_SURAH] += 1.5

    return scores


def _pick_intent_from_scores(scores: dict[QueryIntentKind, float]) -> QueryIntentKind:
    filtered_items = {
        QueryIntentKind.OFF_DOMAIN: scores.get(QueryIntentKind.OFF_DOMAIN, 0.0),
        QueryIntentKind.ASK_TAFSIR_SURAH: scores.get(QueryIntentKind.ASK_TAFSIR_SURAH, 0.0),
        QueryIntentKind.ASK_KISAH: scores.get(QueryIntentKind.ASK_KISAH, 0.0),
        QueryIntentKind.ASK_TEMA: scores.get(QueryIntentKind.ASK_TEMA, 0.0),
    }

    best_kind = max(filtered_items, key=filtered_items.get)
    if filtered_items[best_kind] <= 0:
        return QueryIntentKind.ASK_TEMA
    return best_kind


@lru_cache(maxsize=2048)
def classify_query_intent(query: str) -> QueryIntent:
    normalized = normalize_query_text(query)

    explicit_surah = detect_surah_from_query(query)
    explicit_ayat = extract_ayat_number(query)
    scores = _score_intent_signals(normalized)
    has_story_signal = (
        scores.get(QueryIntentKind.ASK_KISAH, 0.0) > 0
        or bool(re.search(r"\bnabi\s+[a-z']+", normalized))
        or bool(re.search(r"\brasul\s+[a-z']+", normalized))
    )

    if explicit_surah and explicit_ayat is not None:
        kind = QueryIntentKind.ASK_AYAT_SPESIFIK
    elif has_story_signal:
        kind = QueryIntentKind.ASK_KISAH
    elif explicit_surah:
        kind = QueryIntentKind.ASK_TAFSIR_SURAH
    else:
        kind = _pick_intent_from_scores(scores)

    retrieval_query = normalized
    if kind == QueryIntentKind.ASK_KISAH:
        # Hindari over-filter ke satu surah saat query bersifat kisah/peristiwa,
        # karena kisah bisa tersebar lintas surah.
        explicit_surah = None
        explicit_ayat = None
        retrieval_query = _compose_weighted_query(
            normalized,
            _build_generic_story_expansion(normalized),
        )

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