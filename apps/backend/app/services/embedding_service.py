"""
Why: File ini mengelola koneksi ke vector database (Qdrant) dan model embedding HuggingFace untuk mengubah teks query menjadi vektor.
Kegunaan & Manfaat: Menyediakan layanan pencarian semantik (dense retrieval) yang dikombinasikan dengan heuristik metadata filtering dan keyword re-ranking. File ini merupakan komponen core dalam fase "Retrieval" pada arsitektur RAG.

Referensi & Dependensi:
- Qdrant Client: https://qdrant.tech/documentation/
- Langchain HuggingFace Embeddings: https://python.langchain.com/docs/integrations/text_embedding/huggingfacehub/
- Dense Retrieval Concept: https://qdrant.tech/articles/dense-search/
"""

import logging
from dataclasses import dataclass
from typing import Optional

from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import AsyncQdrantClient, QdrantClient, models

from app.config import Settings
from app.services.query_intent import QueryIntentKind, classify_query_intent, normalize_query_text
from app.services.surah_utils import (
    detect_surah_from_query,
    detect_surahs_from_query,
    expand_query_variants,
    normalize_alias_cached,
    resolve_surah_number,
    sanitize_runtime_text,
    story_target_surah_hints,
)

logger = logging.getLogger(__name__)

QUERY_OVERLAP_STOPWORDS = {
    "apa", "yang", "dan", "atau", "dalam", "pada", "tentang", "tafsir", "surah",
    "surat", "ayat", "jelaskan", "ringkas", "tema", "menurut", "berikan", "coba",
    "terakhir", "pertama", "nomor", "berapa", "jumlah", "halaman", "juz",
    "orang", "orang-orang", "iman", "beriman", "wahai", "adalah", "suatu", "sebuah",
    "hukum", "boleh", "apakah", "bagaimana", "mana", "itu", "ini", "allah", "rasul", "nabi",
}
QUERY_TERM_SYNONYMS = {
    "shalat": ("salat", "mendirikan salat", "dirikan salat"),
    "salat": ("shalat", "mendirikan salat", "dirikan salat"),
    "riba": ("bunga", "muamalah"),
    "orang": ("walidain",),
    "tua": ("walidain",),
    "musa": ("fir'aun", "bani israil"),
    "yunus": ("nun", "ikan", "ditelan ikan"),
    "qurban": ("kurban", "sembelih", "hadyu", "udhiyah", "nahr"),
    "kurban": ("qurban", "sembelih", "hadyu", "udhiyah", "nahr"),
    "niat": ("berniat", "sengaja", "tekad", "azam", "ikhlas"),
    "meninggal": ("wafat", "mati", "mayit", "jenazah", "almarhum", "maut"),
    "pacaran": ("zina", "hubungan", "pergaulan", "kekasih", "mendekati zina", "khalwat", "ikhtilat"),
    "berpacaran": ("zina", "hubungan", "pergaulan", "kekasih", "mendekati zina", "khalwat", "ikhtilat"),
    "zina": ("keji", "jalan yang buruk", "pergaulan bebas", "fahisyah"),
    "hubungan": ("pergaulan", "interaksi", "muamalah", "ikatan"),
    "gosip": ("ghibah", "gosipin", "menggunjing", "mencela", "buhtan"),
    "ghibah": ("gosip", "gosipin", "menggunjing", "mencela"),
    "selingkuh": ("khianat", "berkhianat", "zina", "fahisyah"),
    "pamer": ("riya", "sum'ah", "takabbur", "sombong"),
    "sombong": ("takabbur", "angkuh", "pamer"),
    "hutang": ("pinjaman", "dain", "qardh", "mudayanah", "pinjol"),
    "pinjol": ("hutang", "pinjaman", "riba", "bunga"),
    "bunga": ("riba", "kelebihan", "tambahan"),
    "bank": ("riba", "bunga", "muamalah"),
    "rejeki": ("rezeki", "rizq", "karunia", "fadhl", "pemberian", "atha"),
    "rezeki": ("rejeki", "rizq", "karunia", "fadhl", "pemberian", "atha"),
    "korupsi": ("ghulul", "suht", "maling", "mencuri", "harta haram"),
    "maling": ("mencuri", "ghulul", "suht", "harta haram"),
    "jilbab": ("kerudung", "hijab", "khimar", "menutup aurat"),
    "kerudung": ("jilbab", "hijab", "khimar", "menutup aurat"),
    "dandan": ("tabarruj", "berhias", "perhiasan"),
    "healing": ("sakinah", "ketenangan", "ithmi'nan", "obat hati"),
    "self-healing": ("sakinah", "ketenangan", "ithmi'nan", "obat hati"),
    "toxic": ("dhalim", "buruk", "suu' al-qarin"),
    "childfree": ("keturunan", "dzurriyah", "anak"),
    "sholat": ("salat", "shalat"),
    "solat": ("salat", "shalat"),
    "mushola": ("musala", "musholla", "masjid"),
    "musholla": ("musala", "mushola", "masjid"),
    "ustadz": ("ustaz", "ustad"),
    "dzikir": ("zikir", "dhikir", "mengingat allah"),
    "zikir": ("dzikir", "dhikir", "mengingat allah"),
    "qurban": ("kurban", "sembelih"),
    "infaq": ("infak", "sedekah"),
    "muhrim": ("mahram", "ihram"),
    "mahram": ("muhrim", "keluarga haram nikah"),
    "khusnul": ("husnul", "akhir yang baik"),
    "husnul": ("khusnul", "akhir yang baik"),
    "taubat": ("tobat", "kembali"),
    "istiqomah": ("istiqamah", "teguh"),
    "akhlak": ("ahlak", "adab", "budi pekerti"),
    "sunnah": ("sunat", "hadis"),
}


@dataclass
class RetrievedChunk:
    score: float
    dense_score: Optional[float]
    surah: int
    nama_surah: str
    ayat: int
    juz: int
    halaman: int
    teks_arab: str
    transliterasi: str
    terjemahan: str
    tafsir_wajiz: str
    tafsir_tahlili: str
    kategori_surah: str
    arti_surah: str
    catatan_kaki: str
    chunk_index: int
    total_chunks: int


def _with_score(chunk: RetrievedChunk, score: float) -> RetrievedChunk:
    """
    Membuat salinan object RetrievedChunk dengan nilai skor baru.
    Tujuan: Digunakan saat proses lexical re-ranking untuk menyesuaikan bobot akhir tanpa mengubah objek asli.
    """
    return RetrievedChunk(
        score=score,
        dense_score=chunk.dense_score,
        surah=chunk.surah,
        nama_surah=chunk.nama_surah,
        ayat=chunk.ayat,
        juz=chunk.juz,
        halaman=chunk.halaman,
        teks_arab=chunk.teks_arab,
        transliterasi=chunk.transliterasi,
        terjemahan=chunk.terjemahan,
        tafsir_wajiz=chunk.tafsir_wajiz,
        tafsir_tahlili=chunk.tafsir_tahlili,
        kategori_surah=chunk.kategori_surah,
        arti_surah=chunk.arti_surah,
        catatan_kaki=chunk.catatan_kaki,
        chunk_index=chunk.chunk_index,
        total_chunks=chunk.total_chunks,
    )


def _count_field_overlap(searchable_text: str, tokens: list[str]) -> int:
    """
    Menghitung seberapa banyak token query yang cocok dengan field teks target (lexical overlap).
    Tujuan: Fitur pembantu re-ranking untuk memberikan boost (prioritas) pada dokumen yang memiliki exact keyword match.
    """
    normalized = normalize_query_text(searchable_text)
    if not normalized:
        return 0
    return sum(1 for token in tokens if token in normalized)


class EmbeddingService:
    def __init__(self, settings: Settings) -> None:
        """
        Inisialisasi koneksi asinkron dan sinkron ke Qdrant serta load model embedding ke memory.
        Tujuan: Menyiapkan infrastruktur dasar retrieval (Singleton) saat aplikasi baru hidup.
        """
        self._settings = settings
        self._embeddings = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"device": settings.embedding_device},
            encode_kwargs={"normalize_embeddings": True},
        )
        self._qdrant_client = QdrantClient(
            url=settings.qdrant_url,
            check_compatibility=False,
        )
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
        search_hnsw_ef: Optional[int] = None,
        exact_search: bool = False,
        per_query_limit: Optional[int] = None,
    ) -> list[RetrievedChunk]:
        """
        Melakukan pencarian hybrid/dense ke Vector DB berdasarkan semantic query, dibantu oleh lexical boost.
        Tujuan: Mengambil (retrieve) sekumpulan chunk relevan dari dataset Al-Qur'an dan menyeleksi kandidat terbaik yang akan diumpankan ke LLM sebagai konteks RAG.
        """
        intent = classify_query_intent(query)
        variants = expand_query_variants(query, max_variants=5)
        if query and query not in variants:
            variants.insert(0, query)
        variants = variants[:5]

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
        search_filter = models.Filter(must=filter_conditions) if filter_conditions else None

        merged: dict[str, RetrievedChunk] = {}
        limit = per_query_limit if per_query_limit and per_query_limit > 0 else max(top_k * 3, 15)
        search_params = None
        if exact_search or (search_hnsw_ef is not None and search_hnsw_ef > 0):
            search_params = models.SearchParams(
                hnsw_ef=search_hnsw_ef if search_hnsw_ef and search_hnsw_ef > 0 else None,
                exact=bool(exact_search),
            )

        for variant in variants:
            response = await self._async_client.query_points(
                collection_name=self._settings.qdrant_collection,
                query=self._embeddings.embed_query(f"query: {variant}"),
                using="",
                query_filter=search_filter,
                limit=limit,
                with_payload=True,
                search_params=search_params,
            )
            for point in response.points:
                meta = point.payload.get("metadata", {})
                chunk = RetrievedChunk(
                    score=float(point.score),
                    dense_score=float(point.score),
                    surah=int(meta.get("surah", 0)),
                    nama_surah=sanitize_runtime_text(meta.get("nama_surah", "Tidak Diketahui")),
                    ayat=int(meta.get("ayat", 0)),
                    juz=int(meta.get("juz", 0)),
                    halaman=int(meta.get("halaman", 0)),
                    teks_arab=meta.get("teks_arab", ""),
                    transliterasi=sanitize_runtime_text(meta.get("transliterasi", "")),
                    terjemahan=sanitize_runtime_text(meta.get("terjemahan", "")),
                    tafsir_wajiz=sanitize_runtime_text(meta.get("tafsir_wajiz", "")),
                    tafsir_tahlili=sanitize_runtime_text(meta.get("tafsir_tahlili", "")),
                    kategori_surah=sanitize_runtime_text(meta.get("kategori_surah", "")),
                    arti_surah=sanitize_runtime_text(meta.get("arti_surah", "")),
                    catatan_kaki=sanitize_runtime_text(meta.get("catatan_kaki", "")),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    total_chunks=int(meta.get("total_chunks", 1)),
                )
                key = f"{chunk.nama_surah}:{chunk.ayat}"
                if key not in merged or chunk.score > merged[key].score:
                    merged[key] = chunk

        chunks = list(merged.values())
        if chunks and intent.kind in {
            QueryIntentKind.ASK_TAFSIR_SURAH,
            QueryIntentKind.ASK_TEMA,
            QueryIntentKind.ASK_QURAN_METADATA,
            QueryIntentKind.ASK_KISAH,
        }:
            query_tokens = [
                token for token in normalize_query_text(query).split()
                if len(token) >= 4 and token not in QUERY_OVERLAP_STOPWORDS
            ]
            expanded_query_tokens: list[str] = []
            seen_tokens: set[str] = set()
            for token in query_tokens:
                if token not in seen_tokens:
                    expanded_query_tokens.append(token)
                    seen_tokens.add(token)
                for synonym in QUERY_TERM_SYNONYMS.get(token, ()):
                    synonym_norm = normalize_query_text(synonym)
                    if synonym_norm and synonym_norm not in seen_tokens:
                        expanded_query_tokens.append(synonym_norm)
                        seen_tokens.add(synonym_norm)
            reranked: list[RetrievedChunk] = []
            for chunk in chunks:
                verse_overlap = _count_field_overlap(chunk.terjemahan, expanded_query_tokens)
                wajiz_overlap = _count_field_overlap(chunk.tafsir_wajiz, expanded_query_tokens)
                tahlili_overlap = _count_field_overlap(chunk.tafsir_tahlili, expanded_query_tokens)
                surah_overlap = _count_field_overlap(chunk.nama_surah, expanded_query_tokens)
                if intent.kind == QueryIntentKind.ASK_KISAH:
                    weighted_overlap = (
                        (verse_overlap * 3)
                        + (wajiz_overlap * 2)
                        + tahlili_overlap
                    )
                else:
                    weighted_overlap = (
                        (verse_overlap * 3)
                        + (wajiz_overlap * 2)
                        + tahlili_overlap
                        + (surah_overlap * 2)
                    )
                if weighted_overlap > 0:
                    boost = min(0.42, weighted_overlap * 0.05)
                    score = min(1.0, chunk.score * (1.0 + boost))
                    if intent.kind == QueryIntentKind.ASK_KISAH:
                        narrative_overlap = verse_overlap + wajiz_overlap + tahlili_overlap
                        if narrative_overlap == 0 and surah_overlap > 0:
                            score *= 0.72
                        elif narrative_overlap >= 2:
                            score = min(1.0, score * 1.12)
                    reranked.append(_with_score(chunk, round(score, 4)))
                    continue

                # Penalize chunks that miss the thematic focus entirely, especially on
                # thematic/multi-verse requests where dense similarity alone is often noisy.
                if intent.kind in {QueryIntentKind.ASK_TAFSIR_SURAH, QueryIntentKind.ASK_TEMA, QueryIntentKind.ASK_KISAH}:
                    reranked.append(_with_score(chunk, round(chunk.score * 0.78, 4)))
                else:
                    reranked.append(chunk)
            chunks = reranked
        if intent.kind in {QueryIntentKind.ASK_TEMA, QueryIntentKind.ASK_KISAH} and chunks:
            max_score = max(c.score for c in chunks)
            threshold = max(0.12, max_score * 0.45)
            chunks = [
                _with_score(chunk, round(chunk.score * 0.7, 4) if chunk.score < threshold else chunk.score)
                for chunk in chunks
            ]

        if intent.kind == QueryIntentKind.ASK_KISAH and chunks:
            hints = story_target_surah_hints(query)
            if hints:
                reranked: list[RetrievedChunk] = []
                for chunk in chunks:
                    surah_norm = normalize_alias_cached(chunk.nama_surah)
                    narrative_overlap = _count_field_overlap(
                        f"{chunk.terjemahan} {chunk.tafsir_wajiz} {chunk.tafsir_tahlili}",
                        [token for token in expanded_query_tokens if token not in {"quran", "alquran"}],
                    )
                    has_hint = any(hint in surah_norm for hint in hints)
                    if has_hint and narrative_overlap > 0:
                        boost = 1.18
                    elif has_hint:
                        boost = 1.0
                    elif narrative_overlap > 0:
                        boost = 1.08
                    else:
                        boost = 0.88
                    reranked.append(_with_score(chunk, round(min(1.0, chunk.score * boost), 4)))
                chunks = reranked

        chunks.sort(key=lambda item: item.score, reverse=True)
        return chunks

    def health_check(self) -> bool:
        """
        Mengecek konektivitas ping ke Qdrant database.
        Tujuan: Digunakan oleh endpoint readiness probe (health check) agar sistem bisa fail-fast jika Vector DB mati.
        """
        try:
            self._qdrant_client.get_collections()
            return True
        except Exception:
            return False


__all__ = [
    "EmbeddingService",
    "RetrievedChunk",
    "detect_surah_from_query",
    "detect_surahs_from_query",
    "expand_query_variants",
    "resolve_surah_number",
    "sanitize_runtime_text",
]
