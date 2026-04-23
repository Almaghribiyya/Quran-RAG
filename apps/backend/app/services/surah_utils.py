import re
import unicodedata
from functools import lru_cache
from typing import Optional

BROKEN_TEXT_REPLACEMENTS = {
    "\u0091": "'",
    "\u0092": "'",
    "\u0093": '"',
    "\u0094": '"',
    "\u0096": "-",
    "\u0097": "-",
    "\u00a0": " ",
    "\u00b3": "i",
    "\u00b5": "u",
    "\u2032": "'",
    "â€²": "'",
    "â€˜": "'",
    "â€™": "'",
    "â€œ": '"',
    "â€": '"',
    "Â±": "a",
    "Â²": "u",
    "Â³": "i",
    "Âµ": "u",
    "Â¡": "s",
    "Â¦": "h",
    "Â¥": "h",
    "Â£": "kh",
    "Â¤": "z",
    "Â©": "i",
    "Â®": "a",
    "Â¯": "t",
    "Â°": "t",
}


SURAH_CANONICAL_NAMES: dict[int, str] = {
    1: "Al-Fatihah",
    2: "Al-Baqarah",
    3: "Ali Imran",
    4: "An-Nisa",
    5: "Al-Maidah",
    6: "Al-Anam",
    7: "Al-Araf",
    8: "Al-Anfal",
    9: "At-Taubah",
    10: "Yunus",
    11: "Hud",
    12: "Yusuf",
    13: "Ar-Rad",
    14: "Ibrahim",
    15: "Al-Hijr",
    16: "An-Nahl",
    17: "Al-Isra",
    18: "Al-Kahf",
    19: "Maryam",
    20: "Taha",
    21: "Al-Anbiya",
    22: "Al-Hajj",
    23: "Al-Muminun",
    24: "An-Nur",
    25: "Al-Furqan",
    26: "Ash-Shuara",
    27: "An-Naml",
    28: "Al-Qasas",
    29: "Al-Ankabut",
    30: "Ar-Rum",
    31: "Luqman",
    32: "As-Sajdah",
    33: "Al-Ahzab",
    34: "Saba",
    35: "Fatir",
    36: "Yasin",
    37: "As-Saffat",
    38: "Sad",
    39: "Az-Zumar",
    40: "Ghafir",
    41: "Fussilat",
    42: "Ash-Shura",
    43: "Az-Zukhruf",
    44: "Ad-Dukhan",
    45: "Al-Jathiyah",
    46: "Al-Ahqaf",
    47: "Muhammad",
    48: "Al-Fath",
    49: "Al-Hujurat",
    50: "Qaf",
    51: "Adh-Dhariyat",
    52: "At-Tur",
    53: "An-Najm",
    54: "Al-Qamar",
    55: "Ar-Rahman",
    56: "Al-Waqiah",
    57: "Al-Hadid",
    58: "Al-Mujadilah",
    59: "Al-Hashr",
    60: "Al-Mumtahanah",
    61: "As-Saff",
    62: "Al-Jumuah",
    63: "Al-Munafiqun",
    64: "At-Taghabun",
    65: "At-Talaq",
    66: "At-Tahrim",
    67: "Al-Mulk",
    68: "Al-Qalam",
    69: "Al-Haqqah",
    70: "Al-Maarij",
    71: "Nuh",
    72: "Al-Jinn",
    73: "Al-Muzzammil",
    74: "Al-Muddaththir",
    75: "Al-Qiyamah",
    76: "Al-Insan",
    77: "Al-Mursalat",
    78: "An-Naba",
    79: "An-Naziat",
    80: "Abasa",
    81: "At-Takwir",
    82: "Al-Infitar",
    83: "Al-Mutaffifin",
    84: "Al-Inshiqaq",
    85: "Al-Buruj",
    86: "At-Tariq",
    87: "Al-Ala",
    88: "Al-Ghashiyah",
    89: "Al-Fajr",
    90: "Al-Balad",
    91: "Ash-Shams",
    92: "Al-Lail",
    93: "Ad-Duha",
    94: "Ash-Sharh",
    95: "At-Tin",
    96: "Al-Alaq",
    97: "Al-Qadr",
    98: "Al-Bayyinah",
    99: "Az-Zalzalah",
    100: "Al-Adiyat",
    101: "Al-Qariah",
    102: "At-Takathur",
    103: "Al-Asr",
    104: "Al-Humazah",
    105: "Al-Fil",
    106: "Quraisy",
    107: "Al-Maun",
    108: "Al-Kawthar",
    109: "Al-Kafirun",
    110: "An-Nasr",
    111: "Al-Lahab",
    112: "Al-Ikhlas",
    113: "Al-Falaq",
    114: "An-Nas",
}


COMMON_QUERY_WORDS_PATTERN = re.compile(
    r"\b(apa|bagaimana|jelaskan|sebutkan|isi|kandungan|tentang|tentangnya|"
    r"makna|arti|artinya|surah|surat|dalam|pada|di|ke|nomor|no|alquran|"
    r"alqur'an|al-quran|quran|qur'an)\b"
)


LATIN_VARIANT_REPLACEMENTS = {
    "ṣ": "s",
    "ṡ": "s",
    "ḍ": "d",
    "ḥ": "h",
    "ṭ": "t",
    "ẓ": "z",
    "ā": "a",
    "ī": "i",
    "ū": "u",
    "â€˜": "",
    "â€™": "",
    "'": "",
    "ʾ": "",
    "-": " ",
}


def normalize_alias(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text or "")
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    lowered = stripped.lower()
    lowered = lowered.replace("â€™", "'")
    lowered = re.sub(r"[^a-z0-9\s']", " ", lowered)
    return re.sub(r"\s+", " ", lowered).strip()


def strip_query_markers(text: str) -> str:
    cleaned = normalize_alias(text)
    cleaned = cleaned.replace("'", " ").replace("-", " ").replace("_", " ")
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


def story_target_surah_hints(query: str) -> set[str]:
    normalized = normalize_alias_cached(query or "")
    hints: set[str] = set()

    if (
        "yunus" in normalized
        or ("ditelan" in normalized and "ikan" in normalized)
        or "perut ikan" in normalized
        or "ikan besar" in normalized
    ):
        hints.update({"yunus", "anbiya", "saffat"})

    if "aad" in normalized or "ad" in normalized:
        hints.update({"hud", "araf", "shuara", "ahqaf", "qamar"})

    if "tsamud" in normalized:
        hints.update({"hud", "shams", "qamar", "fajr", "shuara"})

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
