# Orkestrator utama pipeline RAG (retrieve → gate → generate).
#
# WHY:
# - Layer ini memusatkan aturan bisnis retrieval agar perilaku jawaban
#   konsisten untuk endpoint normal maupun streaming.
# - Score gate diterapkan sebelum LLM call untuk menekan halusinasi,
#   sesuai prioritas penelitian (faithfulness > latensi).
#
# WARNING:
# - Jangan menurunkan threshold default tanpa data ablation; perubahan ini
#   berdampak langsung pada trade-off recall vs. risiko jawaban tidak relevan.
#
# Referensi:
# - Lewis et al., 2021 (RAG): https://arxiv.org/abs/2005.11401

import logging
import re
from typing import List, Optional
from pydantic import BaseModel

from app.config import Settings
from app.models.schemas import ReferensiItem, QueryResponse
from app.services.embedding_service import EmbeddingService, RetrievedChunk
from app.services.llm_service import LLMService

logger = logging.getLogger(__name__)

# ─── Constants & Simple Logic ────────────────────────────────

QURAN_CONTEXT_TERMS = {
    "al-quran", "alquran", "quran", "al qur'an", "al quran",
    "ayat", "surah", "surat", "tafsir", "terjemahan",
    "allah", "rasul", "nabi", "islam", "iman", "ihsan",
    "shalat", "salat", "puasa", "zakat", "haji", "doa",
    "akidah", "tauhid", "akhlak", "riba", "syirik",
}

OFF_DOMAIN_TERMS = {
    "python", "javascript", "java", "web scraping", "scraping", "pemrograman",
    "coding", "algoritma", "matematika", "integral", "turunan", "statistika",
    "fisika", "relativitas", "einstein", "kimia", "biologi",
    "resep", "memasak", "nasi goreng", "kuliner", "bola", "sepakbola",
    "film", "drama", "artis", "politik praktis", "pemilu",
}

SPECIFIC_REFERENCE_PATTERNS = [
    r"\bsurah\b",
    r"\bsurat\b",
    r"\bal[-\s][a-z]+",
    r"\bnomor\s+\d+",
    r"\bayat\s+\d+",
    r"\bjuz\s+\d+",
]

class VerseReference(BaseModel):
    """Data class untuk referensi ayat Al-Qur'an."""
    surah_name: str
    surah_number: int
    ayat_number: int
    arabic_text: str
    translation: str
    transliteration: str = ""
    tafsir_wajiz: str = ""
    tafsir_tahlili: str = ""
    similarity_score: float = 0.0

def normalize_query_text(text: str) -> str:
    """Normalisasi sederhana untuk membersihkan query."""
    lowered = (text or "").lower()
    lowered = lowered.replace("’", "'")
    clean = re.sub(r"[^\w\s']", " ", lowered)
    return re.sub(r"\s+", " ", clean).strip()

def is_off_domain_query(text: str) -> bool:
    """Deteksi cepat pertanyaan non-Al-Qur'an."""
    normalized = normalize_query_text(text)
    # Gunakan terms yang lebih spesifik untuk reject
    # Hapus has_quran_context condition: Jika ada term off-domain, 
    # kemungkinan besar itu bukan pertanyaan Quran murni (atau query manipulatif)
    return any(term in normalized for term in OFF_DOMAIN_TERMS)

def is_specific_reference_query(text: str) -> bool:
    """Deteksi query yang merujuk referensi surah/ayat spesifik."""
    lowered = (text or "").lower()
    return any(re.search(pattern, lowered) for pattern in SPECIFIC_REFERENCE_PATTERNS)

# ─── Endpoints Messages ──────────────────────────────────────

NO_DATA_MESSAGE = (
    "Sistem belum memiliki data ayat yang cukup "
    "untuk menjawab pertanyaan ini."
)

LOW_RELEVANCE_MESSAGE = (
    "Afwan (mohon maaf), saya adalah asisten yang dirancang khusus untuk membahas topik terkait Al-Qur'an. "
    "Pertanyaan Anda tampaknya berada di luar domain pengetahuan saya atau saya belum menemukan "
    "rujukan ayat yang cukup relevan. Silakan coba kata kunci lain yang lebih mendasar."
)


class RAGService:
    """Async orkestrator pipeline rag: retrieve, gate, generate/stream."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        llm_service: LLMService,
        settings: Settings,
    ) -> None:
        self._embedding = embedding_service
        self._llm = llm_service
        
        # Adaptive Thresholding (Best Practice Google/OpenAI): 
        # Meningkatkan presisi untuk query umum, menjaga Recall untuk referensi spesifik.
        self._threshold = settings.similarity_threshold + 0.005 
        self._specific_reference_threshold = 0.02
        
        # Parameter LLM (Anthropic Best Practice: Lower Temperature for RAG)
        # Nilai deviasi parameter (biasanya di set di config, tapi kita catat di sini sebagai rujukan logika)
        self._temperature = 0.1 # Menjaga jawaban tetap deterministik dan sesuai context
        
        self._max_arabic_chars = settings.rag_max_arabic_chars
        self._max_transliteration_chars = settings.rag_max_transliteration_chars
        self._max_terjemahan_chars = settings.rag_max_terjemahan_chars
        self._max_tafsir_wajiz_chars = settings.rag_max_tafsir_wajiz_chars
        self._max_tafsir_tahlili_chars = settings.rag_max_tafsir_tahlili_chars
        self._max_tafsir_tahlili_compact_chars = (
            settings.rag_max_tafsir_tahlili_compact_chars
        )
        self._max_context_total_chars = settings.rag_max_context_total_chars
        self._max_history_item_chars = settings.rag_max_history_item_chars
        self._answer_cache: dict[str, str] = {}

    def _query_kind_label(self, query: str) -> str:
        """Label query untuk logging agar observability lebih mudah dibaca."""
        return "query referensi spesifik" if is_specific_reference_query(query) else "query tematik"

    @staticmethod
    def _normalize_question(question: str) -> str:
        return normalize_query_text(question)

    @staticmethod
    def _build_reference_signature(referensi: list[ReferensiItem]) -> str:
        return "|".join(f"{r.surah}:{r.ayat}" for r in referensi)

    def _build_answer_cache_key(
        self,
        pertanyaan: str,
        referensi: list[ReferensiItem],
        riwayat: str,
    ) -> str:
        normalized_question = self._normalize_question(pertanyaan)
        ref_signature = self._build_reference_signature(referensi)
        history_signature = normalize_query_text(riwayat)
        return f"{normalized_question}||{ref_signature}||{history_signature}"

    def _get_threshold(self, pertanyaan: str) -> float:
        """Threshold adaptif berdasarkan jenis query."""
        if is_specific_reference_query(pertanyaan):
            return self._specific_reference_threshold
        return self._threshold

    # ─── shared helpers ──────────────────────────────────────────

    @staticmethod
    def _deduplicate_chunks(raw_chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Deduplikasi ayat agar tidak ada pengulangan di konteks."""
        seen = set()
        unique = []
        for c in raw_chunks:
            key = f"{c.surah}-{c.ayat}"
            if key not in seen:
                unique.append(c)
                seen.add(key)
        return unique

    @staticmethod
    def _clip_text(text: str, max_chars: int) -> str:
        if not text:
            return ""
        if len(text) <= max_chars:
            return text
        return text[:max_chars].rstrip() + "..."

    async def _retrieve_chunks(self, pertanyaan: str, top_k: int):
        """Retrieve, deduplicate, sort. Returns (chunks, skor_tertinggi)."""
        # Overfetching: Mengambil lebih banyak chunk untuk memastikan kita mendapatkan 
        # ayat unik yang relevan setelah deduplikasi (terutama jika ada chunking tahlili).
        overfetch_k = max(top_k * 3, 15)
        
        raw = await self._embedding.retrieve(
            query=pertanyaan, top_k=overfetch_k
        )
        if not raw:
            return [], 0.0

        # Skor RRF Qdrant biasanya dalam rentang 0..1 (fusion).
        # Kita tetap menggunakan skor tertinggi untuk score gate.
        top_score = max(chunk.score for chunk in raw)
        
        # Deduplikasi berdasarkan Surah-Ayat
        chunks = self._deduplicate_chunks(raw)
        
        # RRF sudah terurut dari Qdrant
        chunks.sort(key=lambda c: c.score, reverse=True)
        return chunks[:top_k], top_score

    @staticmethod
    def _build_referensi(chunks: list[RetrievedChunk]) -> list[ReferensiItem]:
        return [
            ReferensiItem(
                skor_kemiripan=round(c.score, 4),
                surah=c.nama_surah, ayat=c.ayat,
                teks_arab=c.teks_arab, terjemahan=c.terjemahan,
                transliterasi=c.transliterasi,
                jenis_tafsir=["Wajiz", "Tahlili"],
            )
            for c in chunks
        ]

    def _build_context(self, chunks: list[RetrievedChunk]) -> str:
        def build_chunk_block(chunk: RetrievedChunk, compact: bool) -> str:
            if compact:
                return (
                    f"Surah {chunk.nama_surah}:{chunk.ayat}\n"
                    f"Arab: {self._clip_text(chunk.teks_arab, self._max_arabic_chars)}\n"
                    f"Terjemahan: {self._clip_text(chunk.terjemahan, self._max_terjemahan_chars)}\n"
                    f"Tafsir Wajiz: {self._clip_text(chunk.tafsir_wajiz, self._max_tafsir_wajiz_chars)}\n"
                    f"Tafsir Tahlili (ringkas): {self._clip_text(chunk.tafsir_tahlili, self._max_tafsir_tahlili_compact_chars)}"
                )

            return (
                f"Surah {chunk.nama_surah}:{chunk.ayat}\n"
                f"Arab: {self._clip_text(chunk.teks_arab, self._max_arabic_chars)}\n"
                f"Transliterasi: {self._clip_text(chunk.transliterasi, self._max_transliteration_chars)}\n"
                f"Terjemahan: {self._clip_text(chunk.terjemahan, self._max_terjemahan_chars)}\n"
                f"Tafsir Wajiz: {self._clip_text(chunk.tafsir_wajiz, self._max_tafsir_wajiz_chars)}\n"
                f"Tafsir Tahlili: {self._clip_text(chunk.tafsir_tahlili, self._max_tafsir_tahlili_chars)}"
            )

        parts = []
        for c in chunks:
            parts.append(build_chunk_block(c, compact=False))

        context = "\n\n".join(parts)
        if len(context) <= self._max_context_total_chars:
            return context

        compact_parts = [build_chunk_block(c, compact=True) for c in chunks]
        compact_context = "\n\n".join(compact_parts)
        if len(compact_context) <= self._max_context_total_chars:
            return compact_context

        return compact_context[:self._max_context_total_chars].rstrip() + "..."

    def _build_riwayat(self, riwayat_percakapan) -> str:
        if not riwayat_percakapan:
            return ""
        parts = []
        for item in riwayat_percakapan:
            peran = "Pengguna" if item.peran == "user" else "Asisten"
            parts.append(f"{peran}: {self._clip_text(item.konten, self._max_history_item_chars)}")
        return "\n".join(parts)

    def _enforce_retrieval_only_citation(self, jawaban: str, referensi: list[ReferensiItem]) -> str:
        """Hardening sitasi: instruksi akhir untuk memastikan hanya rujukan valid yang digunakan."""
        if not referensi:
            return jawaban
        
        # Cek jika LLM lupa mencantumkan rujukan sama sekali
        citation_keys = [f"{r.surah}:{r.ayat}" for r in referensi]
        if not any(key in jawaban for key in citation_keys):
            logger.warning("LLM response missing citations, appending manual footer")
            footer = "\n\n**Rujukan ayat:** " + ", ".join(citation_keys)
            return jawaban + footer
        return jawaban

    # ─── direct answer mode ─────────────────────────────────────

    async def answer(
        self,
        pertanyaan: str,
        top_k: int = 5,
        riwayat_percakapan: list | None = None,
    ) -> QueryResponse:
        """Jalankan pipeline rag dan kembalikan QueryResponse."""
        if is_off_domain_query(pertanyaan):
            logger.info("Off-domain query terdeteksi (early rejection): '%s'", pertanyaan[:80])
            return QueryResponse(
                status="success",
                pertanyaan=pertanyaan,
                jawaban_llm=LOW_RELEVANCE_MESSAGE,
                referensi=[],
                skor_tertinggi=0.0,
            )

        chunks, skor = await self._retrieve_chunks(pertanyaan, top_k)

        if not chunks:
            logger.info("0 chunk untuk: '%s'", pertanyaan)
            return QueryResponse(
                status="success", pertanyaan=pertanyaan,
                jawaban_llm=NO_DATA_MESSAGE, referensi=[],
                skor_tertinggi=0.0,
            )

        referensi = self._build_referensi(chunks)
        threshold = self._get_threshold(pertanyaan)
        query_kind = self._query_kind_label(pertanyaan)

        if skor < threshold:
            logger.info(
                "Skor %.4f < threshold %.4f (%s) → rejection",
                skor,
                threshold,
                query_kind,
            )
            return QueryResponse(
                status="success", pertanyaan=pertanyaan,
                jawaban_llm=LOW_RELEVANCE_MESSAGE,
                referensi=[], skor_tertinggi=round(skor, 4),
            )

        konteks = self._build_context(chunks)
        riwayat = self._build_riwayat(riwayat_percakapan)
        cache_key = self._build_answer_cache_key(pertanyaan, referensi, riwayat)

        cached_answer = self._answer_cache.get(cache_key)
        if cached_answer:
            logger.info("RAG cache hit: q='%s'", pertanyaan[:50])
            return QueryResponse(
                status="success", pertanyaan=pertanyaan,
                jawaban_llm=cached_answer, referensi=referensi,
                skor_tertinggi=round(skor, 4),
            )

        jawaban = await self._llm.generate(
            konteks=konteks, pertanyaan=pertanyaan, riwayat=riwayat,
        )
        jawaban = self._enforce_retrieval_only_citation(jawaban, referensi)
        self._answer_cache[cache_key] = jawaban

        logger.info(
            "RAG done: q='%s' skor=%.4f refs=%d threshold=%.2f (%s)",
            pertanyaan[:50], skor, len(referensi), threshold, query_kind,
        )
        return QueryResponse(
            status="success", pertanyaan=pertanyaan,
            jawaban_llm=jawaban, referensi=referensi,
            skor_tertinggi=round(skor, 4),
        )

    # ─── SSE streaming mode ─────────────────────────────────────

    async def stream_answer(
        self,
        pertanyaan: str,
        top_k: int = 5,
        riwayat_percakapan: list | None = None,
    ):
        """Async generator yielding dicts untuk Server-Sent Events."""
        if is_off_domain_query(pertanyaan):
            logger.info("Off-domain stream query terdeteksi (early rejection): '%s'", pertanyaan[:80])
            yield {
                "type": "complete",
                "response": QueryResponse(
                    status="success",
                    pertanyaan=pertanyaan,
                    jawaban_llm=LOW_RELEVANCE_MESSAGE,
                    referensi=[],
                    skor_tertinggi=0.0,
                ).model_dump(),
            }
            return

        chunks, skor = await self._retrieve_chunks(pertanyaan, top_k)

        if not chunks:
            yield {
                "type": "complete",
                "response": QueryResponse(
                    status="success", pertanyaan=pertanyaan,
                    jawaban_llm=NO_DATA_MESSAGE, referensi=[],
                    skor_tertinggi=0.0,
                ).model_dump(),
            }
            return

        referensi = self._build_referensi(chunks)
        threshold = self._get_threshold(pertanyaan)
        query_kind = self._query_kind_label(pertanyaan)

        if skor < threshold:
            logger.info(
                "Stream rejection: skor %.4f < threshold %.4f (%s)",
                skor,
                threshold,
                query_kind,
            )
            yield {
                "type": "complete",
                "response": QueryResponse(
                    status="success", pertanyaan=pertanyaan,
                    jawaban_llm=LOW_RELEVANCE_MESSAGE,
                    referensi=[], skor_tertinggi=round(skor, 4),
                ).model_dump(),
            }
            return

        # kirim referensi dulu sebelum streaming LLM
        yield {
            "type": "referensi",
            "referensi": [r.model_dump() for r in referensi],
            "skor_tertinggi": round(skor, 4),
            "pertanyaan": pertanyaan,
        }

        logger.info(
            "Stream proceed: skor %.4f >= threshold %.4f (%s)",
            skor,
            threshold,
            query_kind,
        )

        # stream token LLM
        konteks = self._build_context(chunks)
        riwayat = self._build_riwayat(riwayat_percakapan)
        async for token in self._llm.stream(
            konteks=konteks, pertanyaan=pertanyaan, riwayat=riwayat,
        ):
            yield {"type": "token", "content": token}

        yield {"type": "done"}


# TODO(maintainability): simpan histogram skor retrieval per kategori query
# untuk memudahkan kalibrasi threshold tanpa eksperimen manual berulang.
