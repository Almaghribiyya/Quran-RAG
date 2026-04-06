# WHY: Utility retrieval dipisah agar aturan normalisasi/deteksi surah dipakai
# ulang lintas test tanpa duplikasi implementasi.
# WARNING: Perubahan normalizer berpotensi menggeser hasil recall; validasi ulang
# test_retrieval_quality wajib dilakukan setelah update fungsi ini.
# Ref: apps/data_pipeline/retrieval_quality_config.py

# =======
# Imports
# =======

import re
import unicodedata

from retrieval_quality_config import (
    NON_QURAN_KEYWORDS,
    SURAH_CANONICAL_NAMES,
    _COMMON_QUERY_WORDS_PATTERN,
)


# =========================
# Text Normalization Helpers
# =========================


def normalize_text(value: str) -> str:
    # WHY: Menyamakan format perbandingan nama surah agar matching deterministic.
    return " ".join(value.lower().replace("'", "").replace("-", " ").split())


def _normalize_alias(text: str) -> str:
    # WHY: Hilangkan diakritik dan karakter non-alfanumerik agar alias multibahasa
    # tetap mudah dipetakan.
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    lowered = stripped.lower()
    lowered = re.sub(r"[^a-z0-9\s]", " ", lowered)
    lowered = re.sub(r"\s+", " ", lowered).strip()
    return lowered


def _build_surah_name_map() -> dict[str, str]:
    # WHY: Alias map dibangun sekali saat import untuk menjaga lookup O(1) per alias.
    mapping: dict[str, str] = {}

    def register(alias: str, official: str) -> None:
        norm = _normalize_alias(alias)
        if norm:
            mapping[norm] = official

    for _, official in SURAH_CANONICAL_NAMES.items():
        normalized = _normalize_alias(official)
        register(normalized, official)
        register(normalized.replace(" ", ""), official)

        parts = normalized.split()
        if parts and parts[0] in {"al", "an", "ar", "as", "at", "ad", "az", "asy", "aq", "a"}:
            register(" ".join(parts[1:]), official)
            register("".join(parts[1:]), official)

    manual_aliases = {
        "ali imran": "Āli 'Imrān",
        "al imran": "Āli 'Imrān",
        "yasin": "Yāsīn",
        "ar rahman": "Ar-Raḥmān",
        "an nas": "An-Nās",
        "al ikhlas": "Al-Ikhlāṣ",
        "an naba": "An-Naba'",
        "annaba": "An-Naba'",
        "al isra": "Al-Isrā'",
        "attaubah": "At-Taubah",
        "bismillah": "Al-Fātiḥah",
        "basmalah": "Al-Fātiḥah",
    }
    for alias, official in manual_aliases.items():
        register(alias, official)

    return mapping


# ====================
# Query Intent Helpers
# ====================

SURAH_NAME_MAP: dict[str, str] = _build_surah_name_map()


def detect_surah_from_query(query: str) -> str | None:
    # WHY: Deteksi ini mengaktifkan metadata filter sehingga query surah spesifik
    # tidak terdilusi oleh retrieval tematik.
    if not query:
        return None

    lowered = query.lower()
    number_match = re.search(r"\b(?:surah|surat)?\s*(?:ke\s*[-:]?\s*)?(\d{1,3})\b", lowered)
    if number_match:
        number = int(number_match.group(1))
        if 1 <= number <= 114:
            return SURAH_CANONICAL_NAMES[number]

    normalized_query = _normalize_alias(query)
    cleaned_query = _COMMON_QUERY_WORDS_PATTERN.sub(" ", normalized_query)
    cleaned_query = re.sub(r"\s+", " ", cleaned_query).strip()

    candidates = sorted(SURAH_NAME_MAP.keys(), key=len, reverse=True)
    for alias in candidates:
        if re.search(rf"\b{re.escape(alias)}\b", cleaned_query):
            return SURAH_NAME_MAP[alias]

    for alias in candidates:
        if re.search(rf"\b{re.escape(alias)}\b", normalized_query):
            return SURAH_NAME_MAP[alias]

    return None


def is_out_of_domain_query(query: str) -> bool:
    # WHY: Heuristik cepat untuk query non-domain sebelum interpretasi skor.
    normalized = _normalize_alias(query)
    words = set(normalized.split())
    return bool(words & NON_QURAN_KEYWORDS)


# ==================
# Assertion Utilities
# ==================

def is_expected_surah_found(results: list[dict], expected_surah: str) -> bool:
    expected_norm = normalize_text(expected_surah)
    for item in results:
        found_norm = normalize_text(item["surah"]) if item.get("surah") else ""
        if found_norm == expected_norm:
            return True
    return False


def print_top_results(results: list[dict], max_rows: int = 3) -> None:
    # WHY: Output ringkas top result memudahkan diagnosis saat test gagal.
    for idx, row in enumerate(results[:max_rows], start=1):
        print(
            f"    {idx}. score={row['score']:.4f} | "
            f"{row['surah']}:{row['ayat']}"
        )
