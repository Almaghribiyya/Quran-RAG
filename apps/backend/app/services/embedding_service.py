# service untuk mengelola model embedding dan operasi retrieval
# ke qdrant vector store. retrieve() async untuk tidak memblokir
# event loop FastAPI saat melakukan similarity search.

import logging
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import QdrantClient, AsyncQdrantClient, models

from app.config import Settings
from app.services.query_intent import classify_query_intent, QueryIntentKind

logger = logging.getLogger(__name__)


_BROKEN_TEXT_REPLACEMENTS = {
    "\u0091": "'",
    "\u0092": "'",
    "\u0093": '"',
    "\u0094": '"',
    "\u0096": "-",
    "\u0097": "-",
    "\u00a0": " ",
    "′": "'",
    "‘": "'",
    "’": "'",
    "“": '"',
    "”": '"',
    "±": "a",
    "²": "u",
    "³": "i",
    "µ": "u",
    "¡": "s",
    "¦": "h",
    "¥": "h",
    "£": "kh",
    "¤": "z",
    "©": "i",
    "®": "a",
    "¯": "t",
    "°": "t",
}


SURAH_CANONICAL_NAMES: dict[int, str] = {
    1: "Al-Fātiḥah",
    2: "Al-Baqarah",
    3: "Āli 'Imrān",
    4: "An-Nisā'",
    5: "Al-Mā'idah",
    6: "Al-An'ām",
    7: "Al-A'rāf",
    8: "Al-Anfāl",
    9: "At-Taubah",
    10: "Yūnus",
    11: "Hūd",
    12: "Yūsuf",
    13: "Ar-Ra'd",
    14: "Ibrāhīm",
    15: "Al-Ḥijr",
    16: "An-Naḥl",
    17: "Al-Isrā'",
    18: "Al-Kahf",
    19: "Maryam",
    20: "Ṭāhā",
    21: "Al-Anbiyā'",
    22: "Al-Ḥajj",
    23: "Al-Mu'minūn",
    24: "An-Nūr",
    25: "Al-Furqān",
    26: "Asy-Syu'arā'",
    27: "An-Naml",
    28: "Al-Qaṣaṣ",
    29: "Al-'Ankabūt",
    30: "Ar-Rūm",
    31: "Luqmān",
    32: "As-Sajdah",
    33: "Al-Aḥzāb",
    34: "Saba'",
    35: "Fāṭir",
    36: "Yāsīn",
    37: "Aṣ-Ṣāffāt",
    38: "Ṣād",
    39: "Az-Zumar",
    40: "Gāfir",
    41: "Fuṣṣilat",
    42: "Asy-Syūrā",
    43: "Az-Zukhruf",
    44: "Ad-Dukhān",
    45: "Al-Jāṡiyah",
    46: "Al-Aḥqāf",
    47: "Muḥammad",
    48: "Al-Fatḥ",
    49: "Al-Ḥujurāt",
    50: "Qāf",
    51: "Aż-Żāriyāt",
    52: "At-Ṭūr",
    53: "An-Najm",
    54: "Al-Qamar",
    55: "Ar-Raḥmān",
    56: "Al-Wāqi'ah",
    57: "Al-Ḥadīd",
    58: "Al-Mujādalah",
    59: "Al-Ḥasyr",
    60: "Al-Mumtaḥanah",
    61: "Aṣ-Ṣaff",
    62: "Al-Jumu'ah",
    63: "Al-Munāfiqūn",
    64: "At-Tagābun",
    65: "At-Talāq",
    66: "At-Taḥrīm",
    67: "Al-Mulk",
    68: "Al-Qalam",
    69: "Al-Ḥāqqah",
    70: "Al-Ma'ārij",
    71: "Nūḥ",
    72: "Al-Jinn",
    73: "Al-Muzzammil",
    74: "Al-Muddaṡṡir",
    75: "Al-Qiyāmah",
    76: "Al-Insān",
    77: "Al-Mursalāt",
    78: "An-Naba'",
    79: "An-Nāzi'āt",
    80: "'Abasa",
    81: "At-Takwīr",
    82: "Al-Infiṭār",
    83: "Al-Muṭaffifīn",
    84: "Al-Insyiqāq",
    85: "Al-Burūj",
    86: "At-Ṭāriq",
    87: "Al-A'lā",
    88: "Al-Gāsyiyah",
    89: "Al-Fajr",
    90: "Al-Balad",
    91: "Asy-Syams",
    92: "Al-Lail",
    93: "Ad-Duḥā",
    94: "Asy-Syarḥ",
    95: "At-Tīn",
    96: "Al-'Alaq",
    97: "Al-Qadr",
    98: "Al-Bayyinah",
    99: "Az-Zalzalah",
    100: "Al-'Adiyāt",
    101: "Al-Qāri'ah",
    102: "At-Takāṡur",
    103: "Al-'Aṣr",
    104: "Al-Humazah",
    105: "Al-Fīl",
    106: "Quraisy",
    107: "Al-Mā'ūn",
    108: "Al-Kauṡar",
    109: "Al-Kāfirūn",
    110: "An-Naṣr",
    111: "Al-Lahab",
    112: "Al-Ikhlāṣ",
    113: "Al-Falaq",
    114: "An-Nās",
}

_COMMON_QUERY_WORDS_PATTERN = re.compile(
    r"\b(apa|bagaimana|jelaskan|sebutkan|isi|kandungan|tentang|tentangnya|"
    r"makna|arti|artinya|surah|surat|dalam|pada|di|ke|nomor|no|alquran|"
    r"alqur'an|al-quran|quran|qur'an)\b"
)


def _normalize_alias(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    lowered = stripped.lower()
    lowered = re.sub(r"[^a-z0-9\s]", " ", lowered)
    lowered = re.sub(r"\s+", " ", lowered).strip()
    return lowered


def _strip_query_markers(text: str) -> str:
    """Normalisasi ringan untuk query search agar typo tanda baca tidak dominan."""
    if not text:
        return ""

    cleaned = _normalize_alias(text)
    cleaned = cleaned.replace("'", " ")
    cleaned = cleaned.replace("-", " ")
    cleaned = cleaned.replace("_", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


_LATIN_VARIANT_REPLACEMENTS = {
    "ṡ": "ts",
    "Ṡ": "ts",
    "ṣ": "s",
    "Ṣ": "s",
    "ḍ": "d",
    "Ḍ": "d",
    "ḥ": "h",
    "Ḥ": "h",
    "ṭ": "t",
    "Ṭ": "t",
    "ẓ": "z",
    "Ẓ": "z",
    "ā": "a",
    "Ā": "a",
    "ī": "i",
    "Ī": "i",
    "ū": "u",
    "Ū": "u",
    "‘": "",
    "’": "",
    "'": "",
    "ʻ": "",
    "-": " ",
}


def _to_common_indonesian_variant(text: str) -> str:
    if not text:
        return ""

    variant = text
    for source, target in _LATIN_VARIANT_REPLACEMENTS.items():
        variant = variant.replace(source, target)
    variant = _normalize_alias(variant)
    variant = re.sub(r"\s+", " ", variant).strip()
    return variant


def sanitize_runtime_text(text: str) -> str:
    """Bersihkan noise mojibake/diakritik rusak pada teks non-Arabic runtime.

    Tujuannya bukan transliterasi akademik sempurna, tetapi membuat teks
    terjemahan/tafsir lebih bersih dan konsisten untuk LLM serta UI.
    """
    if not text:
        return ""

    cleaned = str(text)
    for source, target in _BROKEN_TEXT_REPLACEMENTS.items():
        cleaned = cleaned.replace(source, target)

    cleaned = re.sub(r"[\u0080-\u009f]", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


@lru_cache(maxsize=4096)
def _normalize_alias_cached(text: str) -> str:
    return _normalize_alias(text)


def _build_surah_name_map() -> dict[str, str]:
    mapping: dict[str, str] = {}

    def register(alias: str, official: str) -> None:
        norm = _strip_query_markers(alias)
        if norm:
            mapping[norm] = official

    def register_variants(official: str) -> None:
        normalized = _strip_query_markers(official)
        common_variant = _to_common_indonesian_variant(official)
        register(normalized, official)
        register(normalized.replace(" ", ""), official)
        register(common_variant, official)
        register(common_variant.replace(" ", ""), official)

        parts = normalized.split()
        if parts and parts[0] in {"al", "an", "ar", "as", "at", "ad", "az", "asy", "aq", "a"}:
            compact = " ".join(parts[1:])
            register(compact, official)
            register(compact.replace(" ", ""), official)

        common_parts = common_variant.split()
        if common_parts and common_parts[0] in {"al", "an", "ar", "as", "at", "ad", "az", "asy", "aq", "a"}:
            compact_common = " ".join(common_parts[1:])
            register(compact_common, official)
            register(compact_common.replace(" ", ""), official)

    for _, official in SURAH_CANONICAL_NAMES.items():
        register_variants(official)

    return mapping


# Dictionary alias_lowercase -> nama resmi (mencakup 114 surah).
SURAH_NAME_MAP: dict[str, str] = _build_surah_name_map()
SURAH_NAME_ALIASES_SORTED: list[str] = sorted(
    SURAH_NAME_MAP.keys(), key=len, reverse=True
)
SURAH_CANONICAL_TO_NUMBER: dict[str, int] = {
    name: number for number, name in SURAH_CANONICAL_NAMES.items()
}


def resolve_surah_number(surah_name: str) -> Optional[int]:
    """Konversi nama/alias surah ke nomor surah (1..114) bila memungkinkan."""
    if not surah_name:
        return None

    canonical = surah_name
    normalized_input = _normalize_alias_cached(surah_name)
    mapped_canonical = SURAH_NAME_MAP.get(normalized_input)
    if mapped_canonical:
        canonical = mapped_canonical

    direct = SURAH_CANONICAL_TO_NUMBER.get(canonical)
    if direct is not None:
        return direct

    for number, official in SURAH_CANONICAL_NAMES.items():
        if _normalize_alias_cached(official) == normalized_input:
            return number
    return None


def _story_target_surah_hints(query: str) -> set[str]:
    """Bangun hint surah untuk kisah/peristiwa tertentu secara ringan.

    Hint ini dipakai hanya untuk re-ranking lokal (bukan filter keras) agar
    recall tetap tinggi tetapi presisi untuk pola kisah populer meningkat.
    """
    normalized = _normalize_alias_cached(query or "")
    hints: set[str] = set()

    if (
        "yunus" in normalized
        or ("ditelan" in normalized and "ikan" in normalized)
        or "perut ikan" in normalized
        or "ikan besar" in normalized
    ):
        hints.update({"yunus", "anbiya", "saffat"})

    if "aad" in normalized or "ad" in normalized:
        hints.update({"hud", "araf", "syuara", "ahqaf", "qamar"})

    if "tsamud" in normalized:
        hints.update({"hud", "syams", "qamar", "fajr", "syuara"})

    return hints


@lru_cache(maxsize=2048)
def detect_surah_from_query(query: str) -> Optional[str]:
    """Deteksi nama surah dari query pengguna.

    Strategi:
    - Coba deteksi nomor surah eksplisit (1..114), mis. "surah ke-114".
    - Normalisasi query lalu bersihkan kata umum.
    - Cari alias terpanjang lebih dulu agar lebih presisi.
    """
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

    normalized_query = _strip_query_markers(query)
    cleaned_query = _COMMON_QUERY_WORDS_PATTERN.sub(" ", normalized_query)
    cleaned_query = re.sub(r"\s+", " ", cleaned_query).strip()

    for alias in SURAH_NAME_ALIASES_SORTED:
        if re.search(rf"\b{re.escape(alias)}\b", cleaned_query):
            return SURAH_NAME_MAP[alias]

    # Fallback ke query mentah ter-normalisasi (untuk kasus kata umum terlalu agresif).
    for alias in SURAH_NAME_ALIASES_SORTED:
        if re.search(rf"\b{re.escape(alias)}\b", normalized_query):
            return SURAH_NAME_MAP[alias]

    return None


@lru_cache(maxsize=2048)
def detect_surahs_from_query(query: str, max_matches: int = 3) -> list[str]:
    """Deteksi banyak nama surah dari query pengguna secara stabil.

    Hasil diurutkan mengikuti kemunculan pada query agar intent lebih natural.
    """
    if not query:
        return []

    normalized_query = _strip_query_markers(query)
    cleaned_query = _COMMON_QUERY_WORDS_PATTERN.sub(" ", normalized_query)
    cleaned_query = re.sub(r"\s+", " ", cleaned_query).strip()

    ranked_hits: list[tuple[int, str]] = []
    seen: set[str] = set()
    scope_texts = [cleaned_query, normalized_query]

    for scope_text in scope_texts:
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
    """Buat variasi query deterministik sebelum embedding.

    Tujuan:
    - mengurangi sensitivity terhadap tanda baca/diakritik,
    - menambah variant canonical name yang cocok dengan indeks,
    - tetap menghindari hardcoded alias list.
    """
    if not query:
        return []

    variants: list[str] = []
    seen: set[str] = set()

    def add_variant(text: str) -> None:
        normalized = re.sub(r"\s+", " ", text).strip()
        if not normalized or normalized in seen:
            return
        seen.add(normalized)
        variants.append(normalized)

    base = _strip_query_markers(query)
    add_variant(base)

    compact = _COMMON_QUERY_WORDS_PATTERN.sub(" ", base)
    compact = re.sub(r"\s+", " ", compact).strip()
    add_variant(compact)
    add_variant(compact.replace(" ", ""))

    for surah in detect_surahs_from_query(query, max_matches=max_variants):
        canonical = _strip_query_markers(surah)
        add_variant(canonical)
        add_variant(canonical.replace(" ", ""))

    return variants[:max(1, max_variants)]


@dataclass
class RetrievedChunk:
    """Satu chunk hasil similarity search dari Qdrant."""

    score: float
    dense_score: Optional[float]
    surah: int
    nama_surah: str
    ayat: int
    teks_arab: str
    transliterasi: str
    terjemahan: str
    tafsir_wajiz: str
    tafsir_tahlili: str
    kategori_surah: str
    chunk_index: int
    total_chunks: int


class EmbeddingService:
    """Koneksi ke Qdrant dan operasi async similarity search."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

        self._embeddings = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"device": settings.embedding_device},
            encode_kwargs={"normalize_embeddings": True},
        )

        # klien sync untuk health check
        self._qdrant_client = QdrantClient(
            url=settings.qdrant_url,
            check_compatibility=False,
        )
        # klien async untuk retrieval tanpa blokir event loop
        self._async_client = AsyncQdrantClient(
            url=settings.qdrant_url,
            check_compatibility=False,
        )
        logger.info(
            "EmbeddingService initialized (dense-only): model=%s, qdrant=%s",
            settings.embedding_model,
            settings.qdrant_url,
        )

    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
        surah_name: Optional[str] = None,
        ayat_number: Optional[int] = None,
        auto_detect_surah: bool = True,
    ) -> list[RetrievedChunk]:
        """Cari ayat paling mirip dengan dense cosine similarity (E5)."""
        intent = classify_query_intent(query)
        query_variants = expand_query_variants(query, max_variants=5)
        if query not in query_variants:
            query_variants.insert(0, query)
        query_variants = query_variants[:5]

        detected_surah = surah_name
        if detected_surah is None and auto_detect_surah:
            detected_surah = detect_surah_from_query(query)
        filter_conditions = []

        if detected_surah:
            detected_surah_number = resolve_surah_number(detected_surah)
            if detected_surah_number is not None:
                filter_conditions.append(
                    models.FieldCondition(
                        key="metadata.surah",
                        match=models.MatchValue(value=detected_surah_number),
                    )
                )
            else:
                filter_conditions.append(
                    models.FieldCondition(
                        key="metadata.nama_surah",
                        match=models.MatchValue(value=detected_surah),
                    )
                )

        if ayat_number is not None:
            filter_conditions.append(
                models.FieldCondition(
                    key="metadata.ayat",
                    match=models.MatchValue(value=ayat_number),
                )
            )

        search_filter = (
            models.Filter(must=filter_conditions) if filter_conditions else None
        )

        if search_filter:
            logger.info(
                "Metadata filter aktif: surah=%s ayat=%s query='%s'",
                detected_surah or "-",
                ayat_number if ayat_number is not None else "-",
                query[:80],
            )

        merged: dict[str, RetrievedChunk] = {}
        for variant in query_variants:
            prefixed_query = f"query: {variant}"
            response = await self._async_client.query_points(
                collection_name=self._settings.qdrant_collection,
                query=self._embeddings.embed_query(prefixed_query),
                using="",
                query_filter=search_filter,
                limit=max(top_k * 3, 15),
                with_payload=True,
            )

            for point in response.points:
                meta = point.payload.get("metadata", {})
                chunk = RetrievedChunk(
                    score=float(point.score),
                    dense_score=float(point.score),
                    surah=int(meta.get("surah", 0)),
                    nama_surah=sanitize_runtime_text(meta.get("nama_surah", "Tidak Diketahui")),
                    ayat=int(meta.get("ayat", 0)),
                    teks_arab=meta.get("teks_arab", ""),
                    transliterasi=sanitize_runtime_text(meta.get("transliterasi", "")),
                    terjemahan=sanitize_runtime_text(meta.get("terjemahan", "")),
                    tafsir_wajiz=sanitize_runtime_text(meta.get("tafsir_wajiz", "")),
                    tafsir_tahlili=sanitize_runtime_text(meta.get("tafsir_tahlili", "")),
                    kategori_surah=sanitize_runtime_text(meta.get("kategori_surah", "")),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    total_chunks=int(meta.get("total_chunks", 1)),
                )
                key = f"{chunk.nama_surah}:{chunk.ayat}"
                if key not in merged or chunk.score > merged[key].score:
                    merged[key] = chunk

        chunks: list[RetrievedChunk] = list(merged.values())

        # Penalti out-of-intent ringan untuk query tematik/cerita:
        # dokumen yang sangat rendah relevansinya diturunkan sedikit agar
        # hasil yang lebih sesuai konteks naik ke atas tanpa menghapus recall.
        if intent.kind in {QueryIntentKind.ASK_TEMA, QueryIntentKind.ASK_KISAH} and chunks:
            max_score = max(c.score for c in chunks)
            threshold = max(0.12, max_score * 0.45)
            for idx, chunk in enumerate(chunks):
                if chunk.score < threshold:
                    chunks[idx] = RetrievedChunk(
                        score=round(chunk.score * 0.7, 4),
                        dense_score=chunk.dense_score,
                        surah=chunk.surah,
                        nama_surah=chunk.nama_surah,
                        ayat=chunk.ayat,
                        teks_arab=chunk.teks_arab,
                        transliterasi=chunk.transliterasi,
                        terjemahan=chunk.terjemahan,
                        tafsir_wajiz=chunk.tafsir_wajiz,
                        tafsir_tahlili=chunk.tafsir_tahlili,
                        kategori_surah=chunk.kategori_surah,
                        chunk_index=chunk.chunk_index,
                        total_chunks=chunk.total_chunks,
                    )

        # Boost ringan berbasis hint kisah/peristiwa agar variasi query cerita
        # lebih konsisten menampilkan referensi yang tepat.
        if intent.kind == QueryIntentKind.ASK_KISAH and chunks:
            hints = _story_target_surah_hints(query)
            if hints:
                reranked: list[RetrievedChunk] = []
                for chunk in chunks:
                    surah_norm = _normalize_alias_cached(chunk.nama_surah)
                    adjusted = chunk.score
                    if any(hint in surah_norm for hint in hints):
                        adjusted = round(adjusted * 1.35, 4)
                    else:
                        adjusted = round(adjusted * 0.9, 4)

                    reranked.append(
                        RetrievedChunk(
                            score=adjusted,
                            dense_score=chunk.dense_score,
                            surah=chunk.surah,
                            nama_surah=chunk.nama_surah,
                            ayat=chunk.ayat,
                            teks_arab=chunk.teks_arab,
                            transliterasi=chunk.transliterasi,
                            terjemahan=chunk.terjemahan,
                            tafsir_wajiz=chunk.tafsir_wajiz,
                            tafsir_tahlili=chunk.tafsir_tahlili,
                            kategori_surah=chunk.kategori_surah,
                            chunk_index=chunk.chunk_index,
                            total_chunks=chunk.total_chunks,
                        )
                    )
                chunks = reranked

        chunks.sort(key=lambda c: c.score, reverse=True)
        return chunks

    def health_check(self) -> bool:
        """Cek apakah Qdrant bisa dihubungi (sync untuk probe sederhana)."""
        try:
            self._qdrant_client.get_collections()
            return True
        except Exception:
            return False
