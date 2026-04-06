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

try:
    from rank_bm25 import BM25Okapi
except Exception:
    BM25Okapi = None

from app.config import Settings
from app.models.schemas import ReferensiItem, QueryResponse
from app.services.embedding_service import EmbeddingService, RetrievedChunk
from app.services.llm_service import LLMService

logger = logging.getLogger(__name__)

NO_DATA_MESSAGE = (
    "Sistem belum memiliki data ayat yang cukup "
    "untuk menjawab pertanyaan ini."
)

LOW_RELEVANCE_MESSAGE = (
    "Mohon maaf, saya tidak menemukan ayat Al-Qur'an yang cukup relevan "
    "dengan pertanyaan Anda. Silakan coba ajukan pertanyaan dengan kata kunci "
    "yang lebih spesifik terkait tema dalam Al-Qur'an."
)

_SPECIFIC_REFERENCE_PATTERNS = [
    r"\bsurah\b",
    r"\bsurat\b",
    r"\bal[-\s][a-z]+",
    r"\bnomor\s+\d+",
    r"\bayat\s+\d+",
    r"\bjuz\s+\d+",
]

_QURAN_CONTEXT_TERMS = {
    "al-quran", "alquran", "quran", "al qur'an", "al quran",
    "ayat", "surah", "surat", "tafsir", "terjemahan",
    "allah", "rasul", "nabi", "islam", "iman", "ihsan",
    "shalat", "salat", "puasa", "zakat", "haji", "doa",
    "akidah", "tauhid", "akhlak", "riba", "syirik",
}

_REJECTION_FRAGMENTS = {
    "tidak menemukan ayat al-qur'an yang cukup relevan",
    "sistem belum memiliki data ayat yang cukup",
    "tidak menemukan jawaban pasti untuk pertanyaan anda",
}

_OFF_DOMAIN_TERMS = {
    "python", "javascript", "java", "web scraping", "scraping", "pemrograman",
    "coding", "algoritma", "matematika", "integral", "turunan", "statistika",
    "fisika", "relativitas", "einstein", "kimia", "biologi",
    "resep", "memasak", "nasi goreng", "kuliner",
}

def _normalize_for_match(text: str) -> str:
    """Normalisasi sederhana agar variasi tanda baca tidak memecah deteksi istilah."""
    lowered = (text or "").lower()
    lowered = lowered.replace("’", "'")
    lowered = re.sub(r"[^\w\s]", " ", lowered)
    lowered = re.sub(r"\s+", " ", lowered).strip()
    return lowered


def _clip_text(text: str, max_chars: int) -> str:
    """Potong teks panjang untuk menghemat token prompt tanpa ubah makna inti."""
    value = (text or "").strip()
    if len(value) <= max_chars:
        return value
    return value[:max_chars].rstrip() + "..."


def _is_rejection_like_answer(answer: str) -> bool:
    lowered = (answer or "").lower()
    return any(fragment in lowered for fragment in _REJECTION_FRAGMENTS)


def _strip_generated_reference_section(answer: str) -> str:
    if not answer:
        return ""
    pattern = re.compile(r"\n\s*\*\*\s*rujukan\s+ayat\s*:\s*\*\*[\s\S]*$", re.IGNORECASE)
    return re.sub(pattern, "", answer).rstrip()


def _build_reference_section(referensi: list[ReferensiItem]) -> str:
    if not referensi:
        return ""

    lines = ["**Rujukan ayat:**"]
    for ref in referensi[:3]:
        lines.append(f"- {ref.surah}:{ref.ayat}")
    return "\n".join(lines)


def _enforce_retrieval_only_citation(
    answer: str,
    referensi: list[ReferensiItem],
) -> str:
    """Paksa sitasi akhir hanya berasal dari hasil retrieval.

    Strategi:
    - Hapus blok `Rujukan ayat` buatan model (jika ada)
    - Tambahkan ulang blok `Rujukan ayat` dari referensi retrieval
    - Untuk jawaban rejection/no-data, jangan tambahkan blok rujukan
    """
    body = _strip_generated_reference_section(answer).strip()

    if not body:
        return answer

    if _is_rejection_like_answer(body):
        return body

    section = _build_reference_section(referensi)
    if not section:
        return body

    return f"{body}\n\n{section}"


def _deduplicate_chunks(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Hanya pertahankan chunk dengan skor tertinggi per ayat."""
    seen: dict[str, RetrievedChunk] = {}
    for chunk in chunks:
        key = f"{chunk.surah}-{chunk.ayat}"
        if key not in seen or chunk.score > seen[key].score:
            seen[key] = chunk
    return list(seen.values())


def _is_specific_reference_query(query: str) -> bool:
    """Deteksi query yang merujuk referensi surah/ayat secara spesifik.

    Query tipe ini cenderung menghasilkan skor embedding lebih rendah karena
    named-entity lookup tidak selalu optimal di dense semantic retrieval,
    sehingga diperlakukan dengan threshold yang lebih longgar.
    """
    lowered = (query or "").lower()
    return any(re.search(pattern, lowered) for pattern in _SPECIFIC_REFERENCE_PATTERNS)


def _query_kind_label(query: str) -> str:
    """Label query untuk logging agar observability lebih mudah dibaca."""
    return "query referensi spesifik" if _is_specific_reference_query(query) else "query tematik"


def _is_off_domain_query(query: str) -> bool:
    """Deteksi cepat pertanyaan non-Al-Qur'an untuk rejection dini.

    Aturan:
    - Jika query mengandung istilah non-domain yang eksplisit, DAN
    - Tidak mengandung penanda konteks Al-Qur'an,
    maka query dianggap off-domain.
    """
    lowered = (query or "").lower()
    normalized = _normalize_for_match(query)

    has_off_domain_term = any(
        term in lowered or _normalize_for_match(term) in normalized
        for term in _OFF_DOMAIN_TERMS
    )
    has_quran_context = any(
        term in lowered or _normalize_for_match(term) in normalized
        for term in _QURAN_CONTEXT_TERMS
    )
    return has_off_domain_term and not has_quran_context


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
        self._threshold = settings.similarity_threshold
        self._specific_reference_threshold = 0.60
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
        self._hybrid_bm25_enabled = settings.hybrid_bm25_enabled
        self._hybrid_bm25_alpha = max(0.0, min(1.0, settings.hybrid_bm25_alpha))
        self._hybrid_bm25_candidate_pool = max(4, settings.hybrid_bm25_candidate_pool)
        self._answer_cache: dict[str, str] = {}

    @staticmethod
    def _normalize_question(question: str) -> str:
        normalized = _normalize_for_match(question)
        return normalized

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
        history_signature = _normalize_for_match(riwayat)
        return f"{normalized_question}||{ref_signature}||{history_signature}"

    def _get_threshold(self, pertanyaan: str) -> float:
        """Threshold adaptif berdasarkan jenis query.

        WHY:
        - Query named-entity (surah/ayat/juz) cenderung under-score di dense
          retrieval, jadi diberi ambang lebih longgar untuk menghindari false reject.
        """
        if _is_specific_reference_query(pertanyaan):
            return self._specific_reference_threshold
        return self._threshold

    # ─── shared helpers ──────────────────────────────────────────

    @staticmethod
    def _tokenize_text(text: str) -> list[str]:
        normalized = _normalize_for_match(text)
        return [token for token in normalized.split() if token]

    @staticmethod
    def _min_max_normalize(values: list[float]) -> list[float]:
        if not values:
            return []
        min_v, max_v = min(values), max(values)
        if max_v - min_v < 1e-9:
            return [1.0 for _ in values]
        return [(v - min_v) / (max_v - min_v) for v in values]

    def _bm25_bounded_rerank(
        self,
        chunks: list[RetrievedChunk],
        pertanyaan: str,
    ) -> list[RetrievedChunk]:
        if not self._hybrid_bm25_enabled or not chunks:
            return chunks

        query_tokens = self._tokenize_text(pertanyaan)
        if not query_tokens:
            return chunks

        corpus = [
            self._tokenize_text(
                f"{chunk.nama_surah} {chunk.ayat} {chunk.terjemahan} {chunk.tafsir_wajiz}"
            )
            for chunk in chunks
        ]

        if BM25Okapi is not None:
            bm25 = BM25Okapi(corpus)
            bm25_scores = list(bm25.get_scores(query_tokens))
        else:
            bm25_scores = [
                float(len(set(query_tokens).intersection(set(doc_tokens))))
                for doc_tokens in corpus
            ]

        dense_scores = [chunk.score for chunk in chunks]
        dense_norm = self._min_max_normalize(dense_scores)
        bm25_norm = self._min_max_normalize(bm25_scores)

        fused = []
        alpha = self._hybrid_bm25_alpha
        for idx, chunk in enumerate(chunks):
            fusion_score = alpha * dense_norm[idx] + (1.0 - alpha) * bm25_norm[idx]
            fused.append((fusion_score, chunk))

        fused.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in fused]

    async def _retrieve_chunks(self, pertanyaan: str, top_k: int):
        """Retrieve, deduplicate, sort. Returns (chunks, skor_tertinggi)."""
        overfetch_k = min(max(top_k + 2, self._hybrid_bm25_candidate_pool), 20)
        raw = await self._embedding.retrieve(
            query=pertanyaan, top_k=overfetch_k
        )
        if not raw:
            return [], 0.0

        dense_top_score = max(chunk.score for chunk in raw)
        chunks = _deduplicate_chunks(raw)
        chunks.sort(key=lambda c: c.score, reverse=True)
        chunks = self._bm25_bounded_rerank(chunks, pertanyaan)
        chunks = chunks[:top_k]
        return chunks, dense_top_score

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
                    f"Arab: {_clip_text(chunk.teks_arab, self._max_arabic_chars)}\n"
                    f"Terjemahan: {_clip_text(chunk.terjemahan, self._max_terjemahan_chars)}\n"
                    f"Tafsir Wajiz: {_clip_text(chunk.tafsir_wajiz, self._max_tafsir_wajiz_chars)}\n"
                    f"Tafsir Tahlili (ringkas): {_clip_text(chunk.tafsir_tahlili, self._max_tafsir_tahlili_compact_chars)}"
                )

            return (
                f"Surah {chunk.nama_surah}:{chunk.ayat}\n"
                f"Arab: {_clip_text(chunk.teks_arab, self._max_arabic_chars)}\n"
                f"Transliterasi: {_clip_text(chunk.transliterasi, self._max_transliteration_chars)}\n"
                f"Terjemahan: {_clip_text(chunk.terjemahan, self._max_terjemahan_chars)}\n"
                f"Tafsir Wajiz: {_clip_text(chunk.tafsir_wajiz, self._max_tafsir_wajiz_chars)}\n"
                f"Tafsir Tahlili: {_clip_text(chunk.tafsir_tahlili, self._max_tafsir_tahlili_chars)}"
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
            parts.append(f"{peran}: {_clip_text(item.konten, self._max_history_item_chars)}")
        return "\n".join(parts)

    # ─── direct answer mode ─────────────────────────────────────

    async def answer(
        self,
        pertanyaan: str,
        top_k: int = 5,
        riwayat_percakapan: list | None = None,
    ) -> QueryResponse:
        """Jalankan pipeline rag dan kembalikan QueryResponse."""
        if _is_off_domain_query(pertanyaan):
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
        query_kind = _query_kind_label(pertanyaan)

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
        jawaban = _enforce_retrieval_only_citation(jawaban, referensi)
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
        if _is_off_domain_query(pertanyaan):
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
        query_kind = _query_kind_label(pertanyaan)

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
