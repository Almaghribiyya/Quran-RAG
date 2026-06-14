import re
import unicodedata
from functools import lru_cache
from typing import Optional

from app.services.surah_constants import (
    BROKEN_TEXT_REPLACEMENTS,
    COMMON_QUERY_WORDS_REGEX,
    LATIN_VARIANT_REPLACEMENTS,
    SURAH_CANONICAL_NAMES,
    SURAH_TOTAL_AYAT,
)

COMMON_QUERY_WORDS_PATTERN = re.compile(COMMON_QUERY_WORDS_REGEX)


def normalize_alias(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text or "")
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    lowered = stripped.lower()
    lowered = lowered.replace("Ã¢â‚¬â„¢", "'")
    lowered = re.sub(r"[^a-z0-9\s']", " ", lowered)
    return re.sub(r"\s+", " ", lowered).strip()


def strip_query_markers(text: str) -> str:
    cleaned = normalize_alias(text)
    cleaned = cleaned.replace("'", "").replace("-", " ").replace("_", " ")
    return re.sub(r"\s+", " ", cleaned).strip()


def to_common_indonesian_variant(text: str) -> str:
    variant = text or ""
    for source, target in LATIN_VARIANT_REPLACEMENTS.items():
        variant = variant.replace(source, target)
    return strip_query_markers(variant)


def sanitize_runtime_text(text: str) -> str:
    if not text:
        return ""
    cleaned = str(text)
    for source, target in BROKEN_TEXT_REPLACEMENTS.items():
        cleaned = cleaned.replace(source, target)
    cleaned = re.sub(r"[\u0080-\u009f]", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


@lru_cache(maxsize=4096)
def normalize_alias_cached(text: str) -> str:
    return normalize_alias(text)


def _build_surah_name_map() -> dict[str, str]:
    mapping: dict[str, str] = {}

    def register(alias: str, official: str) -> None:
        norm = strip_query_markers(alias)
        if norm:
            mapping[norm] = official

    def register_variants(official: str) -> None:
        normalized = strip_query_markers(official)
        common_variant = to_common_indonesian_variant(official)
        register(normalized, official)
        register(normalized.replace(" ", ""), official)
        register(common_variant, official)
        register(common_variant.replace(" ", ""), official)

        prefixes = {"al", "an", "ar", "as", "at", "ad", "az", "ash", "aq", "a"}
        parts = normalized.split()
        if parts and parts[0] in prefixes:
            compact = " ".join(parts[1:])
            register(compact, official)
            register(compact.replace(" ", ""), official)

        common_parts = common_variant.split()
        if common_parts and common_parts[0] in prefixes:
            compact_common = " ".join(common_parts[1:])
            register(compact_common, official)
            register(compact_common.replace(" ", ""), official)

    for official in SURAH_CANONICAL_NAMES.values():
        register_variants(official)
    return mapping


SURAH_NAME_MAP: dict[str, str] = _build_surah_name_map()
SURAH_NAME_ALIASES_SORTED: list[str] = sorted(SURAH_NAME_MAP, key=len, reverse=True)
SURAH_CANONICAL_TO_NUMBER: dict[str, int] = {
    name: number for number, name in SURAH_CANONICAL_NAMES.items()
}


def resolve_surah_number(surah_name: str) -> Optional[int]:
    if not surah_name:
        return None

    canonical = surah_name
    normalized_input = normalize_alias_cached(surah_name)
    mapped = SURAH_NAME_MAP.get(normalized_input)
    if mapped:
        canonical = mapped

    direct = SURAH_CANONICAL_TO_NUMBER.get(canonical)
    if direct is not None:
        return direct

    for number, official in SURAH_CANONICAL_NAMES.items():
        if normalize_alias_cached(official) == normalized_input:
            return number
    return None


def resolve_total_ayat(surah_name: str) -> Optional[int]:
    surah_number = resolve_surah_number(surah_name)
    if surah_number is None:
        return None
    return SURAH_TOTAL_AYAT.get(surah_number)


def story_target_surah_hints(query: str) -> set[str]:
    normalized = normalize_alias_cached(query or "")
    hints: set[str] = set()

    # --- 25 NABI & RASUL ---
    if any(k in normalized for k in ["adam", "hawa", "qabil", "habil", "khuldi", "manusia pertama"]):
        hints.update({"baqarah", "araf", "taha", "maidah", "hijr", "sad"})
    if "idris" in normalized:
        hints.update({"maryam", "anbiya"})
    if any(k in normalized for k in ["nuh", "banjir besar", "bahtera", "kapal nuh", "kan'an", "kanan"]):
        hints.update({"nuh", "hud", "qamar", "araf", "shuara", "anbiya", "mukminun"})
    if any(k in normalized for k in ["hud", "kaum aad", "kaum ad", "angin tofan"]):
        hints.update({"hud", "araf", "shuara", "ahqaf", "qamar", "haqqah", "fajr"})
    if any(k in normalized for k in ["saleh", "shaleh", "tsamud", "unta betina", "memotong unta"]):
        hints.update({"hud", "shams", "qamar", "fajr", "shuara", "araf", "haqqah", "hijr"})
    if any(k in normalized for k in ["ibrahim", "namrud", "api dingin", "bapak tauhid", "membangun kabah"]):
        hints.update({"ibrahim", "anbiya", "baqarah", "saffat", "shuara", "mumtahanah"})
    if any(k in normalized for k in ["luth", "sodom", "homoseksual", "hujan batu"]):
        hints.update({"hud", "hijr", "ankabut", "araf", "qamar", "shuara"})
    if any(k in normalized for k in ["ismail", "menyembelih anak", "zamzam"]):
        hints.update({"saffat", "baqarah", "ibrahim", "maryam"})
    if "ishaq" in normalized or "ishak" in normalized:
        hints.update({"saffat", "hud", "ibrahim"})
    if "yaqub" in normalized or "yakub" in normalized:
        hints.update({"yusuf", "baqarah", "maryam"})
    if any(k in normalized for k in ["yusuf", "zulaikha", "sumur", "mesir", "tafsir mimpi", "saudara yusuf"]):
        hints.update({"yusuf", "ghafir"})
    if "ayyub" in normalized or "ayub" in normalized or "penyakit kulit" in normalized:
        hints.update({"anbiya", "sad"})
    if "syuaib" in normalized or "madyan" in normalized or "mengurangi timbangan" in normalized:
        hints.update({"hud", "araf", "shuara", "ankabut"})
    if any(k in normalized for k in ["musa", "firaun", "fir'aun", "laut merah", "tongkat ular", "thursina", "taurat", "bani israil"]):
        hints.update({"qasas", "taha", "araf", "yunus", "shuara", "baqarah", "naziat", "qamar"})
    if "harun" in normalized:
        hints.update({"taha", "qasas", "araf", "maryam", "yunus"})
    if "zulkifli" in normalized or "dzulkifli" in normalized:
        hints.update({"anbiya", "sad"})
    if any(k in normalized for k in ["daud", "zabur", "jalut", "goliath", "melunakkan besi"]):
        hints.update({"sad", "baqarah", "anbiya", "saba"})
    if any(k in normalized for k in ["sulaiman", "balqis", "hud hud", "semut", "jin", "istana kaca"]):
        hints.update({"naml", "saba", "sad", "anbiya"})
    if "ilyas" in normalized or "baal" in normalized:
        hints.update({"saffat", "anam"})
    if "ilyasa" in normalized:
        hints.update({"sad", "anam"})
    if any(k in normalized for k in ["yunus", "ikan paus", "ditelan ikan", "nun"]):
        hints.update({"yunus", "anbiya", "saffat", "qalam"})
    if "zakariya" in normalized or "mihrab" in normalized:
        hints.update({"maryam", "ali imran", "anbiya"})
    if "yahya" in normalized:
        hints.update({"maryam", "ali imran", "anbiya"})
    if any(k in normalized for k in ["isa", "maryam", "al masih", "injil", "salib", "berbicara saat bayi", "hawariyyun"]):
        hints.update({"maryam", "ali imran", "maidah", "zukhruf", "saff", "nisa"})
    if any(k in normalized for k in ["muhammad", "ahmad", "rasulullah", "yatim", "khatamun nabiyyin", "isra miraj"]):
        hints.update({"muhammad", "ahzab", "fath", "isra", "duha", "inshirah", "najm"})

    # --- TOKOH POSITIF & NEGATIF LAINNYA ---
    if any(k in normalized for k in ["kahfi", "pemuda gua", "anjing", "tidur 300 tahun", "raja zalim"]):
        hints.update({"kahf"})
    if any(k in normalized for k in ["dzulqarnain", "zulkarnain", "tembok besi", "yakjuj", "makjuj", "yajuj"]):
        hints.update({"kahf", "anbiya"})
    if "luqman" in normalized or "nasihat anak" in normalized:
        hints.update({"luqman"})
    if "khidir" in normalized or "khidr" in normalized or "perahu dibocorkan" in normalized:
        hints.update({"kahf"})
    if "qarun" in normalized or "qorun" in normalized or "kunci gudang" in normalized:
        hints.update({"qasas", "ankabut", "ghafir"})
    if "haman" in normalized or "menara tinggi" in normalized:
        hints.update({"qasas", "ghafir"})
    if "abu lahab" in normalized or "istri abu lahab" in normalized or "kayu bakar" in normalized:
        hints.update({"lahab"})
    if "samiri" in normalized or "patung anak sapi" in normalized:
        hints.update({"taha"})
    if "azab" in normalized and ("gajah" in normalized or "abrahah" in normalized or "burung ababil" in normalized):
        hints.update({"fil"})
    if "ashabul ukhdud" in normalized or "parit api" in normalized:
        hints.update({"buruj"})
    if "thalut" in normalized or "raja thalut" in normalized or "minum air sungai" in normalized:
        hints.update({"baqarah"})
    if "asiyah" in normalized or "istri firaun" in normalized:
        hints.update({"tahrim"})
    if "zaid" in normalized or "anak angkat" in normalized:
        hints.update({"ahzab"})

    # --- PERISTIWA / LOKASI SPESIFIK ---
    if "badr" in normalized or "badar" in normalized:
        hints.update({"ali imran", "anfal"})
    if "uhud" in normalized:
        hints.update({"ali imran"})
    if "khandaq" in normalized or "ahzab" in normalized or "parit" in normalized:
        hints.update({"ahzab"})
    if "hunain" in normalized or "hunayn" in normalized:
        hints.update({"taubah"})
    if "tabuk" in normalized:
        hints.update({"taubah"})
    if "fathu makkah" in normalized or "penaklukan makkah" in normalized:
        hints.update({"fath", "nasr"})

    return hints


@lru_cache(maxsize=2048)
def detect_surah_from_query(query: str) -> Optional[str]:
    if not query:
        return None

    lowered = query.lower()
    number_match = re.search(
        r"\b(?:surah|surat)\s*(?:ke\s*[-:]?\s*)?(\d{1,3})\b",
        lowered,
    )
    if number_match:
        number = int(number_match.group(1))
        if 1 <= number <= 114:
            return SURAH_CANONICAL_NAMES[number]

    normalized_query = strip_query_markers(query)
    cleaned_query = COMMON_QUERY_WORDS_PATTERN.sub(" ", normalized_query)
    cleaned_query = re.sub(r"\s+", " ", cleaned_query).strip()

    for alias in SURAH_NAME_ALIASES_SORTED:
        if re.search(rf"\b{re.escape(alias)}\b", cleaned_query):
            return SURAH_NAME_MAP[alias]

    for alias in SURAH_NAME_ALIASES_SORTED:
        if re.search(rf"\b{re.escape(alias)}\b", normalized_query):
            return SURAH_NAME_MAP[alias]

    return None


@lru_cache(maxsize=2048)
def detect_surahs_from_query(query: str, max_matches: int = 3) -> list[str]:
    if not query:
        return []

    normalized_query = strip_query_markers(query)
    cleaned_query = COMMON_QUERY_WORDS_PATTERN.sub(" ", normalized_query)
    cleaned_query = re.sub(r"\s+", " ", cleaned_query).strip()

    ranked_hits: list[tuple[int, str]] = []
    seen: set[str] = set()

    for scope_text in (cleaned_query, normalized_query):
        if not scope_text:
            continue
        for alias in SURAH_NAME_ALIASES_SORTED:
            match = re.search(rf"\b{re.escape(alias)}\b", scope_text)
            if not match:
                continue
            canonical = SURAH_NAME_MAP[alias]
            if canonical in seen:
                continue
            ranked_hits.append((match.start(), canonical))
            seen.add(canonical)

    ranked_hits.sort(key=lambda item: item[0])
    return [canonical for _, canonical in ranked_hits[: max(1, max_matches)]]


def expand_query_variants(query: str, max_variants: int = 5) -> list[str]:
    if not query:
        return []

    variants: list[str] = []
    seen: set[str] = set()

    def add_variant(text: str) -> None:
        normalized = re.sub(r"\s+", " ", text).strip()
        if normalized and normalized not in seen:
            seen.add(normalized)
            variants.append(normalized)

    base = strip_query_markers(query)
    add_variant(base)

    compact = COMMON_QUERY_WORDS_PATTERN.sub(" ", base)
    compact = re.sub(r"\s+", " ", compact).strip()
    add_variant(compact)
    add_variant(compact.replace(" ", ""))

    for surah in detect_surahs_from_query(query, max_matches=max_variants):
        canonical = strip_query_markers(surah)
        add_variant(canonical)
        add_variant(canonical.replace(" ", ""))

    return variants[: max(1, max_variants)]
