"""
Why: File ini mengelola koneksi ke vector database (Qdrant) dan model embedding HuggingFace untuk mengubah teks query menjadi vektor.
Kegunaan & Manfaat: Menyediakan layanan pencarian semantik (dense retrieval) dengan filter metadata dasar. File ini merupakan komponen core dalam fase "Retrieval" pada arsitektur RAG.

Referensi & Dependensi:
- Qdrant Client: https://qdrant.tech/documentation/
- Langchain HuggingFace Embeddings: https://python.langchain.com/docs/integrations/text_embedding/huggingfacehub/
- Dense Retrieval Concept: https://qdrant.tech/articles/dense-search/
"""

import logging
from dataclasses import dataclass
from typing import Any, Optional

from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import AsyncQdrantClient, QdrantClient, models

from app.config import Settings
from app.services.surah_utils import (
    detect_surah_from_query,
    detect_surahs_from_query,
    expand_query_variants,
    resolve_surah_number,
    sanitize_runtime_text,
)

logger = logging.getLogger(__name__)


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


def _clamp_unit_score(score: float) -> float:
    """Menjaga skor tetap berada pada rentang [0, 1]."""
    return max(0.0, min(1.0, float(score)))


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
        Melakukan pencarian dense ke Vector DB berdasarkan semantic query.
        Tujuan: Mengambil (retrieve) sekumpulan chunk relevan dari dataset Al-Qur'an dan menyeleksi kandidat terbaik yang akan diumpankan ke LLM sebagai konteks RAG.
        """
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
                dense_score = _clamp_unit_score(float(point.score))
                chunk = RetrievedChunk(
                    score=dense_score,
                    dense_score=dense_score,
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
        # Gunakan skor dense asli dari vector database sebagai satu-satunya dasar ranking.
        # Tidak ada penyesuaian skor tambahan agar skor tetap merepresentasikan retrieval riil.
        chunks.sort(
            key=lambda item: _clamp_unit_score(
                item.dense_score if item.dense_score is not None else item.score
            ),
            reverse=True,
        )
        return chunks

    @staticmethod
    def _to_vector_list(raw_vector: Any) -> list[float]:
        """
        Normalisasi berbagai bentuk output vector Qdrant menjadi list float 1D.
        Tujuan: Menjamin endpoint inspeksi dapat membaca vector unnamed maupun named vector.
        """
        if raw_vector is None:
            return []

        if hasattr(raw_vector, "model_dump"):
            raw_vector = raw_vector.model_dump()

        if isinstance(raw_vector, dict):
            # Prioritaskan key umum unnamed/default.
            for key in ("", "default", "text"):
                candidate = raw_vector.get(key)
                if isinstance(candidate, list) and candidate:
                    if isinstance(candidate[0], list):
                        return [float(x) for x in candidate[0]]
                    return [float(x) for x in candidate]

            # Fallback ke nilai list pertama yang valid.
            for candidate in raw_vector.values():
                if isinstance(candidate, list) and candidate:
                    if isinstance(candidate[0], list):
                        return [float(x) for x in candidate[0]]
                    return [float(x) for x in candidate]
            return []

        if isinstance(raw_vector, list):
            if raw_vector and isinstance(raw_vector[0], list):
                return [float(x) for x in raw_vector[0]]
            return [float(x) for x in raw_vector]

        return []

    @staticmethod
    def _point_id_to_string(point_id: Any) -> str:
        """
        Konversi ID point Qdrant ke string aman untuk response JSON.
        """
        if point_id is None:
            return ""
        if hasattr(point_id, "num") and getattr(point_id, "num") is not None:
            return str(getattr(point_id, "num"))
        if hasattr(point_id, "uuid") and getattr(point_id, "uuid") is not None:
            return str(getattr(point_id, "uuid"))
        return str(point_id)

    async def inspect_vector_sample(
        self,
        query: str,
        top_k: int = 1,
        vector_preview_size: int = 12,
        include_full_vector: bool = False,
    ) -> dict[str, Any] | None:
        """
        Ambil satu kandidat point retrieval beserta representasi vektornya dari Qdrant.
        Tujuan: Mendukung kebutuhan observasi dimensi embedding (mis. 768) untuk verifikasi akademik/diagnostik.
        """
        query_vector = self._embeddings.embed_query(f"query: {query}")
        response = await self._async_client.query_points(
            collection_name=self._settings.qdrant_collection,
            query=query_vector,
            using="",
            limit=max(1, int(top_k)),
            with_payload=True,
            with_vectors=True,
        )
        if not response.points:
            return None

        point = response.points[0]
        vector_values = self._to_vector_list(getattr(point, "vector", None))
        metadata = (getattr(point, "payload", {}) or {}).get("metadata", {}) or {}
        preview_size = max(1, int(vector_preview_size))

        return {
            "score": _clamp_unit_score(float(getattr(point, "score", 0.0))),
            "point_id": self._point_id_to_string(getattr(point, "id", None)),
            "vector_dimension": len(vector_values),
            "vector_preview": vector_values[:preview_size],
            "vector_full": vector_values if include_full_vector else [],
            "metadata": {
                "surah": int(metadata.get("surah", 0)),
                "nama_surah": sanitize_runtime_text(metadata.get("nama_surah", "")),
                "ayat": int(metadata.get("ayat", 0)),
                "juz": int(metadata.get("juz", 0)),
                "halaman": int(metadata.get("halaman", 0)),
            },
        }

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
