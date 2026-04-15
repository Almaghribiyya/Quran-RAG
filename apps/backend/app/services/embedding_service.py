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
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, AsyncQdrantClient, models
from fastembed import SparseTextEmbedding

from app.config import Settings
from app.services.query_intent import classify_query_intent, QueryIntentKind

logger = logging.getLogger(__name__)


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


@lru_cache(maxsize=4096)
def _normalize_alias_cached(text: str) -> str:
    return _normalize_alias(text)


def _build_surah_name_map() -> dict[str, str]:
    mapping: dict[str, str] = {}

    def register(alias: str, official: str) -> None:
        norm = _normalize_alias_cached(alias)
        if norm:
            mapping[norm] = official

    for _, official in SURAH_CANONICAL_NAMES.items():
        normalized = _normalize_alias(official)

        # Alias dasar: nama resmi ter-normalisasi.
        register(normalized, official)

        # Alias tanpa spasi: contoh "alfatihah".
        register(normalized.replace(" ", ""), official)

        # Alias tanpa artikel awal untuk query ringkas: contoh "fatihah".
        parts = normalized.split()
        if parts and parts[0] in {"al", "an", "ar", "as", "at", "ad", "az", "asy", "aq", "a"}:
            register(" ".join(parts[1:]), official)
            register("".join(parts[1:]), official)

    # Tambahan alias populer Indonesia untuk meningkatkan recall query umum.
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
    }
    for alias, official in manual_aliases.items():
        register(alias, official)

    return mapping


# Dictionary alias_lowercase -> nama resmi (mencakup 114 surah).
SURAH_NAME_MAP: dict[str, str] = _build_surah_name_map()
SURAH_NAME_ALIASES_SORTED: list[str] = sorted(
    SURAH_NAME_MAP.keys(), key=len, reverse=True
)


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

    normalized_query = _normalize_alias_cached(query)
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
        self._sparse_embeddings = SparseTextEmbedding(model_name="prithivida/Splade_PP_en_v1")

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

        try:
            self._vector_store = QdrantVectorStore(
                client=self._qdrant_client,
                async_client=self._async_client,
                collection_name=settings.qdrant_collection,
                embedding=self._embeddings,
            )
        except TypeError:
            # Kompatibilitas untuk versi langchain_qdrant yang belum mendukung
            # parameter async_client pada konstruktor.
            logger.warning(
                "QdrantVectorStore tidak mendukung async_client; menggunakan mode kompatibilitas."
            )
            self._vector_store = QdrantVectorStore(
                client=self._qdrant_client,
                collection_name=settings.qdrant_collection,
                embedding=self._embeddings,
            )
        logger.info(
            "EmbeddingService initialized (async): model=%s, qdrant=%s",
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
        """Cari ayat yang paling mirip secara async menggunakan Hybrid Search (RRF).

        Strategi:
        - Prefetch 1: Sparse Vector Search (Keywords via SPLADE).
        - Prefetch 2: Dense Vector Search (Semantic via E5).
        - Fusion: Reciprocal Rank Fusion (RRF) untuk menggabungkan skor.
        """
        intent = classify_query_intent(query)

        # prefix "query: " wajib untuk model e5 agar similarity search optimal
        prefixed_query = f"query: {query}"

        # Generate Sparse Vector
        sparse_vec_iter = self._sparse_embeddings.embed([query])
        sparse_vec = next(sparse_vec_iter)

        detected_surah = surah_name
        if detected_surah is None and auto_detect_surah:
            detected_surah = detect_surah_from_query(query)
        filter_conditions = []

        if detected_surah:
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

        # Execute Hybrid Query via Query API (Batch/Prefetch mode)
        # Note: Kita menggunakan client async mentah untuk kontrol penuh atas Prefetch/Fusion
        response = await self._async_client.query_points(
            collection_name=self._settings.qdrant_collection,
            prefetch=[
                # Prefetch 1: Keyword/Sparse
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse_vec.indices.tolist(),
                        values=sparse_vec.values.tolist()
                    ),
                    using="sparse_keywords",
                    filter=search_filter,
                    limit=top_k * 3,
                ),
                # Prefetch 2: Semantic/Dense
                models.Prefetch(
                    query=self._embeddings.embed_query(prefixed_query),
                    using="", # default dense
                    filter=search_filter,
                    limit=top_k * 3,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
            with_payload=True,
        )

        dense_scores_by_ref: dict[tuple[int, int], float] = {}
        dense_response = await self._async_client.query_points(
            collection_name=self._settings.qdrant_collection,
            query=self._embeddings.embed_query(prefixed_query),
            using="",
            query_filter=search_filter,
            limit=max(top_k * 6, 20),
            with_payload=True,
        )
        for point in dense_response.points:
            meta = point.payload.get("metadata", {})
            key = (int(meta.get("surah", 0)), int(meta.get("ayat", 0)))
            dense_score = float(point.score)
            existing = dense_scores_by_ref.get(key)
            if existing is None or dense_score > existing:
                dense_scores_by_ref[key] = dense_score

        chunks: list[RetrievedChunk] = []
        for point in response.points:
            meta = point.payload.get("metadata", {})
            key = (int(meta.get("surah", 0)), int(meta.get("ayat", 0)))
            chunks.append(
                RetrievedChunk(
                    score=float(point.score),
                    dense_score=dense_scores_by_ref.get(key),
                    surah=int(meta.get("surah", 0)),
                    nama_surah=meta.get("nama_surah", "Tidak Diketahui"),
                    ayat=int(meta.get("ayat", 0)),
                    teks_arab=meta.get("teks_arab", ""),
                    transliterasi=meta.get("transliterasi", ""),
                    terjemahan=meta.get("terjemahan", ""),
                    tafsir_wajiz=meta.get("tafsir_wajiz", ""),
                    tafsir_tahlili=meta.get("tafsir_tahlili", ""),
                    kategori_surah=meta.get("kategori_surah", ""),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    total_chunks=int(meta.get("total_chunks", 1)),
                )
            )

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

        # chunks.sort(key=lambda c: c.score, reverse=True) # RRF sudah terurut
        return chunks

    def health_check(self) -> bool:
        """Cek apakah Qdrant bisa dihubungi (sync untuk probe sederhana)."""
        try:
            self._qdrant_client.get_collections()
            return True
        except Exception:
            return False
