"""
Why: File ini adalah jantung dari sistem Q&A (komposer utama pipeline RAG). Menggabungkan EmbeddingService dan LLMService untuk memproses pertanyaan user dari hulu ke hilir.
Kegunaan & Manfaat: Menyediakan orkestrasi lengkap: memahami intent pertanyaan, menjaga batasan budget token, memanggil retrieval, menyusun prompt konteks, streaming jawaban, dan menyimpan histori sesi.

Referensi & Dependensi:
- RAG Concepts (Retrieval-Augmented Generation): https://arxiv.org/abs/2005.11401
- Server-Sent Events (SSE) pattern: https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events
"""

import logging
import math
import re
from dataclasses import dataclass

from app import messages
from app.config import Settings
from app.models.schemas import QueryResponse, ReferensiItem
from app.services import rag_helpers as helpers
from app.services.embedding_service import EmbeddingService, RetrievedChunk
from app.services.llm_service import LLMService
from app.services.rag_retrieval import RetrievalConfig, RetrievalCoordinator
from app.services.query_intent import (
    QueryIntent,
    QueryIntentKind,
    classify_query_intent,
    has_quran_domain_signal,
    is_acknowledgement_query,
    is_context_dependent_followup,
    is_gratitude_query,
    is_greeting_query,
    is_help_query,
    is_sensitive_refusal_query,
    is_strong_out_of_domain_query,
    normalize_query_text,
)

logger = logging.getLogger(__name__)


class SessionBudgetExceededError(Exception):
    """Pengecualian khusus (custom exception) ketika akumulasi teks interaksi melampaui batas alokasi memori sesi."""
    def __init__(self, message: str, *, current_chars: int, max_chars: int) -> None:
        super().__init__(message)
        self.current_chars = current_chars
        self.max_chars = max_chars


@dataclass
class _PreparedResponse:
    """
    Data class internal untuk menyimpan state respons (chunks, intent, skor) sebelum masuk ke fase generasi LLM.
    Tujuan: Memisahkan logika preparasi (retrieval & filter) dari logika generasi LLM yang kompleks.
    """
    intent: QueryIntent
    chunks: list[RetrievedChunk]
    referensi_all: list[ReferensiItem]
    referensi_user: list[ReferensiItem]
    skor: float
    threshold: float
    answer_mode: str


class RAGService:
    """Modul orkestrator utama yang menyatukan siklus pemahaman kueri, pencarian, dan pembentukan respons streaming."""

    # Pemetaan statis (static namespace proxy) ke modul pembantu eksternal demi efisiensi pemanggilan runtime
    _strip_reference_mentions_for_summary = staticmethod(helpers.strip_reference_mentions_for_summary)
    _looks_like_followup_query = staticmethod(helpers.looks_like_followup_query)
    _should_use_history_for_query = staticmethod(helpers.should_use_history_for_query)
    _prioritize_history_references_for_followup = staticmethod(helpers.prioritize_history_references_for_followup)
    _sanitize_llm_output = staticmethod(helpers.sanitize_llm_output)
    _postprocess_answer_by_mode = staticmethod(helpers.postprocess_answer_by_mode)
    _align_answer_citations = staticmethod(helpers.align_answer_citations)
    _select_answer_aligned_references = staticmethod(helpers.select_answer_aligned_references)
    _build_surah_alias_metadata_answer = staticmethod(helpers.build_surah_alias_metadata_answer)
    _merge_answer_with_metadata_summary = staticmethod(helpers.merge_answer_with_metadata_summary)
    _iter_summary_tokens = staticmethod(helpers.iter_summary_tokens)

    @staticmethod
    def _build_zero_reference_response(
        pertanyaan: str,
        jawaban: str,
        clarification_options: list[str] | None = None,
    ) -> QueryResponse:
        """Menyusun objek respons instan standar `QueryResponse` tanpa lampiran referensi kartu ayat (Zero-Reference Response)."""
        return QueryResponse(
            status="success",
            pertanyaan=pertanyaan,
            jawaban_llm=jawaban,
            referensi=[],
            follow_up="",
            clarification_options=clarification_options or [],
            pesan_moral_grounded="",
            skor_tertinggi=0.0,
        )

    def __init__(self, embedding_service: EmbeddingService, llm_service: LLMService, settings: Settings) -> None:
        """
        Inisialisasi service utama RAG.
        Tujuan: Menyimpan referensi ke dependency yang dibutuhkan dan mengatur parameter operasi (threshold, batas history) dari konfigurasi.
        """
        self._embedding = embedding_service
        self._llm = llm_service
        self._threshold = settings.similarity_threshold + 0.005
        self._specific_reference_threshold = max(0.68, self._threshold - 0.10)
        self._enable_mid_confidence_response = settings.rag_enable_mid_confidence_response
        self._mid_confidence_margin = settings.rag_mid_confidence_margin
        self._mid_confidence_min_score = settings.rag_mid_confidence_min_score
        self._history_turn_limit = settings.rag_history_turn_limit
        self._max_history_item_chars = settings.rag_max_history_item_chars
        self._max_history_total_chars = settings.rag_max_history_total_chars
        self._followup_history_turn_limit = settings.rag_followup_history_turn_limit
        self._followup_history_item_chars = settings.rag_followup_history_item_chars
        self._followup_history_total_chars = settings.rag_followup_history_total_chars
        self._session_char_budget = settings.rag_session_char_budget
        self._session_token_budget = settings.rag_session_token_budget
        self._enable_retrieval_escalation = settings.rag_enable_retrieval_escalation
        self._retrieval_borderline_margin = max(0.0, settings.rag_retrieval_borderline_margin)
        self._enable_context_extractive_compression = settings.rag_enable_context_extractive_compression
        self._context_evidence_sentences_per_field = max(
            1,
            settings.rag_context_evidence_sentences_per_field,
        )
        self._context_reorder_for_lost_middle = settings.rag_context_reorder_for_lost_middle
        self._enable_style_rewrite = settings.rag_enable_style_rewrite
        self._enable_style_rewrite_stream = settings.rag_enable_style_rewrite_stream
        self._answer_cache: dict[str, str] = {}
        self._context_limits = helpers.ContextLimits(
            max_arabic_chars=settings.rag_max_arabic_chars,
            max_transliteration_chars=settings.rag_max_transliteration_chars,
            max_terjemahan_chars=settings.rag_max_terjemahan_chars,
            max_tafsir_wajiz_chars=settings.rag_max_tafsir_wajiz_chars,
            max_tafsir_tahlili_chars=settings.rag_max_tafsir_tahlili_chars,
            max_tafsir_tahlili_compact_chars=settings.rag_max_tafsir_tahlili_compact_chars,
            max_context_total_chars=settings.rag_max_context_total_chars,
        )
        self._retrieval = RetrievalCoordinator(
            embedding_service=self._embedding,
            llm_service=self._llm,
            config=RetrievalConfig(
                enable_ambiguous_query_rewrite=settings.rag_enable_ambiguous_query_rewrite,
                enable_retrieval_escalation=settings.rag_enable_retrieval_escalation,
                enable_semantic_theme_bridge=settings.rag_enable_semantic_theme_bridge,
                semantic_theme_bridge_max_candidates=max(
                    0, settings.rag_semantic_theme_bridge_max_candidates
                ),
                retrieval_borderline_margin=max(0.0, settings.rag_retrieval_borderline_margin),
                retrieval_escalation_hnsw_ef=max(0, settings.rag_retrieval_escalation_hnsw_ef),
                retrieval_escalation_exact=settings.rag_retrieval_escalation_exact,
                retrieval_quality_min_hits=max(1, settings.rag_retrieval_quality_min_hits),
                retrieval_quality_floor_score=max(0.0, settings.rag_retrieval_quality_floor_score),
                followup_history_turn_limit=settings.rag_followup_history_turn_limit,
                followup_history_item_chars=settings.rag_followup_history_item_chars,
                followup_history_total_chars=settings.rag_followup_history_total_chars,
                followup_rewrite_max_chars=settings.rag_followup_rewrite_max_chars,
            ),
        )

    @staticmethod
    def _get_intent(pertanyaan: str) -> QueryIntent:
        """Mengklasifikasikan kueri mentah pengguna ke dalam struktur data objek QueryIntent."""
        return classify_query_intent(pertanyaan)

    def _query_kind_label(self, query: str) -> str:
        """Mengambil teks label penjelas bahasa Indonesia untuk jenis kueri aktif."""
        return helpers.query_kind_label(self._get_intent(query))

    @staticmethod
    def _estimate_session_char_usage(pertanyaan: str, riwayat_percakapan) -> int:
        """Menghitung total muatan karakter gabungan antara pertanyaan baru dengan seluruh teks riwayat obrolan."""
        total_chars = len((pertanyaan or "").strip())
        for item in riwayat_percakapan or []:
            konten = (getattr(item, "konten", "") or "").strip()
            if konten:
                total_chars += len(konten)
        return total_chars

    @staticmethod
    def _estimate_tokens_from_chars(total_chars: int) -> int:
        """
        
        WHY: Heuristik konservatif lintas bahasa; cukup stabil untuk guard sesi.
        """
        return max(0, math.ceil(total_chars / 4))

    def _estimate_session_token_usage(self, pertanyaan: str, riwayat_percakapan) -> int:
        """Mengonversi estimasi muatan karakter sesi obrolan menjadi estimasi unit token LLM."""
        total_chars = self._estimate_session_char_usage(pertanyaan, riwayat_percakapan)
        return self._estimate_tokens_from_chars(total_chars)

    def ensure_session_budget(
        self,
        pertanyaan: str,
        riwayat_percakapan=None,
        session_total_chars: int | None = None,
        session_total_tokens: int | None = None,
    ) -> None:
        """
        Memvalidasi estimasi token dan karakter percakapan agar tidak melampaui limit model.
        Tujuan: Mencegah serangan resource exhaustion dan menghindari error context window limit dari LLM.
        """
        total_chars = (
            session_total_chars
            if session_total_chars and session_total_chars > 0
            else self._estimate_session_char_usage(pertanyaan, riwayat_percakapan)
        )
        total_tokens = (
            session_total_tokens
            if session_total_tokens and session_total_tokens > 0
            else self._estimate_session_token_usage(pertanyaan, riwayat_percakapan)
        )
        if total_chars <= self._session_char_budget and total_tokens <= self._session_token_budget:
            return
        logger.info(
            "Session budget exceeded: chars=%d/%d tokens=%d/%d",
            total_chars,
            self._session_char_budget,
            total_tokens,
            self._session_token_budget,
        )
        raise SessionBudgetExceededError(
            messages.SESSION_BUDGET_EXCEEDED_MESSAGE,
            current_chars=total_chars,
            max_chars=self._session_char_budget,
        )

    def _get_threshold(self, pertanyaan: str) -> float:
        """
        Menentukan nilai minimum kecocokan (similarity threshold) dinamis berdasarkan intent.
        Tujuan: Memastikan query spesifik ayat harus sangat presisi, sementara query tematik lebih longgar.
        """
        intent = self._get_intent(pertanyaan)
        if intent.kind == QueryIntentKind.ASK_SYSTEM_IDENTITY:
            return 0.0
        if intent.kind in {QueryIntentKind.ASK_TAFSIR_SURAH, QueryIntentKind.ASK_AYAT_SPESIFIK}:
            return self._specific_reference_threshold
        if intent.kind in {
            QueryIntentKind.ASK_SURAH_METADATA,
            QueryIntentKind.ASK_ENTITY_ALIAS,
            QueryIntentKind.ASK_QURAN_METADATA,
        }:
            return max(self._threshold + 0.06, 0.76)
        if intent.kind in {QueryIntentKind.ASK_TEMA, QueryIntentKind.ASK_KISAH}:
            # Melonggarkan sedikit untuk tema agar query natural lebih mudah terjawab
            return max(0.70, self._threshold - 0.03)
        return self._threshold

    def _can_use_mid_confidence_response(self, intent: QueryIntent, skor: float, threshold: float) -> bool:
        """
        Memeriksa apakah skor retrieval cukup untuk diberikan jawaban mid-confidence.
        Tujuan: Memberikan jawaban halus (soft rejection) jika sistem kurang yakin daripada langsung menolak pertanyaan secara kaku.
        """
        if not self._enable_mid_confidence_response:
            return False
        if not helpers.should_offer_mid_confidence_response(intent):
            return False
        return helpers.is_mid_confidence_score(
            score=skor,
            threshold=threshold,
            margin=self._mid_confidence_margin,
            min_score=self._mid_confidence_min_score,
        )

    def _needs_retrieval_escalation(
        self,
        intent: QueryIntent,
        top_score: float,
        threshold: float,
    ) -> bool:
        """Kompatibilitas private API untuk test; logika tetap konsisten."""
        if not self._enable_retrieval_escalation:
            return False
        if intent.kind in {
            QueryIntentKind.ASK_SYSTEM_IDENTITY,
            QueryIntentKind.ASK_CONVERSATION_SUMMARY,
            QueryIntentKind.ASK_SURAH_METADATA,
            QueryIntentKind.ASK_QURAN_METADATA,
            QueryIntentKind.ASK_AYAT_SPESIFIK,
        }:
            return False
        low = max(0.0, threshold - self._retrieval_borderline_margin)
        high = threshold + self._retrieval_borderline_margin
        return low <= top_score <= high

    async def _apply_style_rewrite_if_enabled(
        self,
        pertanyaan: str,
        answer_mode: str,
        jawaban: str,
        referensi: list[ReferensiItem],
        *,
        stream_mode: bool = False,
    ) -> str:
        """Mengeksekusi penulisan ulang gaya bahasa (style rewrite) respons final LLM agar lebih rapi serta melakukan pembersihan klaim sitasi ilegal hulu."""
        if not jawaban.strip():
            return jawaban
        if stream_mode and not self._enable_style_rewrite_stream:
            return jawaban
        if not stream_mode and not self._enable_style_rewrite:
            return jawaban
        if helpers.is_refusal_answer(jawaban):
            return jawaban

        allowed = ", ".join(f"{ref.surah}:{ref.ayat}" for ref in referensi) if referensi else "-"
        rewritten = await self._llm.rewrite_answer_style(
            pertanyaan=pertanyaan,
            answer_mode=answer_mode,
            core_answer=jawaban,
            allowed_references=allowed,
        )
        rewritten = helpers.postprocess_answer_by_mode(
            helpers.sanitize_llm_output(rewritten),
            answer_mode,
        )
        if not rewritten:
            return jawaban

        mentioned = helpers.extract_reference_keys_from_text(rewritten)
        allowed_keys = {
            f"{helpers.normalize_reference_surah_key(ref.surah)}:{ref.ayat}" for ref in referensi
        }
        unsupported = {key for key in mentioned if key not in allowed_keys}
        if unsupported:
            rewritten = helpers.remove_unsupported_reference_mentions(rewritten, unsupported)
        return rewritten or jawaban

    async def _build_history_aware_retrieval_query(
        self,
        intent: QueryIntent,
        riwayat_percakapan,
    ) -> str:
        """
        Menyambung query saat ini dengan riwayat percakapan sebelumnya.
        Tujuan: Menjawab pertanyaan turunan (follow-up) tanpa kehilangan konteks subjek yang sedang dibahas.
        """
        base_query = intent.retrieval_query.strip()
        contextual_surah_name = None
        if (
            riwayat_percakapan
            and intent.explicit_ayat is not None
            and not intent.explicit_surah
        ):
            contextual_surah_name = helpers.extract_last_surah_mention(
                riwayat_percakapan,
                scan_items=self._followup_history_turn_limit,
            )
        if (
            not riwayat_percakapan
            or intent.explicit_surah
            or (intent.explicit_ayat is not None and not contextual_surah_name)
        ):
            return base_query
        if contextual_surah_name and intent.explicit_ayat is not None:
            return f"{base_query} surah {contextual_surah_name} ayat {intent.explicit_ayat}".strip()
        if not helpers.should_use_history_for_query(intent.normalized_query):
            return base_query

        anchor = helpers.build_history_anchor(
            riwayat_percakapan,
            max_items=self._followup_history_turn_limit,
            max_item_chars=self._followup_history_item_chars,
        )
        if not anchor:
            return base_query

        history_window = helpers.build_recent_history_window(
            riwayat_percakapan,
            max_items=self._followup_history_turn_limit,
            max_item_chars=self._followup_history_item_chars,
            max_total_chars=self._followup_history_total_chars,
        )
        rewritten = await self._llm.rewrite_followup_query(
            query=base_query,
            conversation_history=history_window,
            max_history_chars=self._followup_history_total_chars,
        )
        rewritten = rewritten.strip()
        topic_keywords = helpers.extract_history_topic_keywords(
            riwayat_percakapan,
            max_items=self._followup_history_turn_limit,
            max_keywords=4,
        )
        if rewritten and rewritten != base_query:
            if topic_keywords and not any(token in rewritten for token in topic_keywords[:2]):
                rewritten = f"{rewritten} {' '.join(topic_keywords[:2])}".strip()
            return rewritten
        # Hanya gabungkan kata kunci/jangkar sejarah jika kueri terdeteksi sebagai follow-up nyata.
        # Ini mencegah bertahannya topik lama ("topic stickiness") mengontaminasi kata kunci kueri baru.
        if helpers.looks_like_followup_query(intent.normalized_query):
            if topic_keywords:
                return (
                    f"{base_query} {' '.join(topic_keywords)} "
                    f"konteks percakapan sebelumnya: {anchor}"
                ).strip()
            return f"{base_query} konteks percakapan sebelumnya: {anchor}".strip()
            
        return base_query

    @staticmethod
    def _get_explicit_quran_domain_hint(pertanyaan: str, intent: QueryIntent) -> bool:
        """Memeriksa apakah terdapat petunjuk eksplisit penunjuk domain pembahasan Al-Qur'an pada teks atau objek intent kueri."""
        if intent.explicit_surah or intent.explicit_ayat is not None:
            return True
        return has_quran_domain_signal(pertanyaan)

    @staticmethod
    def _should_use_out_of_domain_refusal(pertanyaan: str, intent: QueryIntent) -> bool:
        """Menilai apakah kueri yang diajukan bernilai mutlak di luar jangkauan domain (Out-of-Domain) bahasan asisten AI."""
        if is_strong_out_of_domain_query(pertanyaan):
            return True
        if intent.explicit_surah or intent.explicit_ayat is not None:
            return False
        if intent.kind in {
            QueryIntentKind.ASK_SYSTEM_IDENTITY,
            QueryIntentKind.ASK_CONVERSATION_SUMMARY,
            QueryIntentKind.ASK_SURAH_METADATA,
            QueryIntentKind.ASK_ENTITY_ALIAS,
            QueryIntentKind.ASK_QURAN_METADATA,
        }:
            return False
        return not has_quran_domain_signal(pertanyaan)

    def _build_final_refusal_payload(
        self,
        pertanyaan: str,
        intent: QueryIntent,
        score: float,
        threshold: float,
    ) -> tuple[str, list[str]]:
        """Merakit paket payload string respons penolakan ramah beserta opsi tombol klarifikasi pemulihan kasus kueri ber-skor rendah/sensitif."""
        if is_sensitive_refusal_query(pertanyaan):
            return helpers.build_static_response("sensitive_refusal"), []
        if self._should_use_out_of_domain_refusal(pertanyaan, intent):
            return helpers.build_static_response("out_of_domain"), []
        return (
            helpers.build_low_confidence_message(
                intent=intent,
                pertanyaan=pertanyaan,
                referensi=[],
                score=score,
                threshold=threshold,
            ),
            helpers.build_clarification_options(intent, []),
        )

    @staticmethod
    def _build_refusal_recovery_answer(
        intent: QueryIntent,
        referensi: list[ReferensiItem],
    ) -> str:
        """Membangun teks alternatif penyelamat respons (Recovery Answer) dari potongan teks terjemahan/tafsir riil ketika LLM mendadak melakukan penolakan sepihak."""
        if not referensi:
            return ""
        opening = "Berdasarkan rujukan ayat yang ditemukan, berikut penjelasan ringkas yang relevan:"
        if intent.kind == QueryIntentKind.ASK_KISAH:
            opening = "Berdasarkan rujukan ayat yang ditemukan, kisah ini dapat dipahami secara ringkas sebagai berikut:"
        if intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH:
            opening = "Berdasarkan rujukan ayat yang ditemukan, tafsir ringkasnya adalah sebagai berikut:"
        lines: list[str] = []
        for ref in referensi[: min(3, len(referensi))]:
            snippet = helpers.clip_text_by_sentence(
                (ref.tafsir_wajiz or ref.terjemahan or "").strip(),
                220,
            ).strip()
            if snippet:
                lines.append(f"- Surah {ref.surah} ayat {ref.ayat}: {snippet}")
            else:
                lines.append(f"- Surah {ref.surah} ayat {ref.ayat}.")
        if not lines:
            return ""
        follow_up = (
            "Jika Anda ingin, saya bisa lanjutkan ke fokus hukum, hikmah, "
            "atau penerapan praktis dari ayat-ayat ini."
        )
        return f"{opening}\n" + "\n".join(lines) + f"\n\n{follow_up}"

    def _build_answer_cache_key(self, pertanyaan: str, referensi: list[ReferensiItem], riwayat: str) -> str:
        """Membuat string kunci penanda unik gabungan (*cache key generator*) untuk kebutuhan pengelolaan mekanisme caching jawaban."""
        intent = self._get_intent(pertanyaan)
        ref_signature = helpers.build_reference_signature(referensi)
        return f"{intent.normalized_query}||{ref_signature}||{normalize_query_text(riwayat)}"

    @staticmethod
    def _should_include_history_in_answer_prompt(
        intent: QueryIntent,
        riwayat_percakapan,
    ) -> bool:
        """Menentukan secara tegas apakah dokumen teks blok sejarah chat harus disuntikkan langsung ke dalam prompt pembentuk jawaban LLM."""
        if not riwayat_percakapan:
            return False
        if intent.kind == QueryIntentKind.ASK_CONVERSATION_SUMMARY:
            return True
        if intent.explicit_ayat is not None and not intent.explicit_surah:
            return True
        return (
            helpers.should_use_history_for_query(intent.normalized_query)
            or helpers.looks_like_followup_query(intent.normalized_query)
        )

    async def _retrieve_chunks(self, pertanyaan: str, top_k: int, riwayat_percakapan=None):
        """Kompatibilitas private API untuk test; delegasi ke coordinator modular."""
        intent = self._get_intent(pertanyaan)
        threshold = self._get_threshold(pertanyaan)
        chunks, skor = await self._retrieval.retrieve_chunks(
            pertanyaan=pertanyaan,
            top_k=top_k,
            riwayat_percakapan=riwayat_percakapan,
            intent=intent,
            threshold=threshold,
        )
        return chunks, skor, intent

    def _build_special_response(self, intent: QueryIntent, pertanyaan: str, riwayat_percakapan):
        """
        Menhandle jenis pertanyaan umum (salam, terima kasih, out of domain) yang tidak memerlukan pencarian Vector DB.
        Tujuan: Menghemat token LLM dan kueri database untuk percakapan basa-basi serta mempercepat latensi respons.
        """
        if is_greeting_query(pertanyaan):
            return self._build_zero_reference_response(
                pertanyaan,
                helpers.build_static_response("greeting"),
            )
        if is_gratitude_query(pertanyaan):
            return self._build_zero_reference_response(
                pertanyaan,
                helpers.build_static_response("gratitude"),
            )
        if is_help_query(pertanyaan):
            return self._build_zero_reference_response(
                pertanyaan,
                helpers.build_help_response(),
            )
        if is_sensitive_refusal_query(pertanyaan):
            return self._build_zero_reference_response(
                pertanyaan,
                helpers.build_static_response("sensitive_refusal"),
            )
        if is_strong_out_of_domain_query(pertanyaan):
            return self._build_zero_reference_response(
                pertanyaan,
                helpers.build_static_response("out_of_domain"),
            )
        if (
            not riwayat_percakapan
            and intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK
            and intent.explicit_ayat is not None
            and not intent.explicit_surah
        ):
            answer, clarification_options = helpers.build_missing_surah_response(intent.explicit_ayat)
            return self._build_zero_reference_response(
                pertanyaan,
                answer,
                clarification_options=clarification_options,
            )
        if (
            not riwayat_percakapan
            and intent.kind != QueryIntentKind.ASK_QURAN_METADATA
            and is_context_dependent_followup(pertanyaan)
        ):
            answer, clarification_options = helpers.build_missing_context_response()
            return self._build_zero_reference_response(
                pertanyaan,
                answer,
                clarification_options=clarification_options,
            )
        if not riwayat_percakapan and is_acknowledgement_query(pertanyaan):
            return self._build_zero_reference_response(
                pertanyaan,
                helpers.build_static_response("acknowledgement"),
            )
        if intent.kind == QueryIntentKind.ASK_SYSTEM_IDENTITY:
            answer = helpers.postprocess_answer_by_mode(helpers.build_system_identity_answer(), "identity")
        elif intent.kind == QueryIntentKind.ASK_CONVERSATION_SUMMARY:
            answer = helpers.build_history_only_summary(riwayat_percakapan, self._history_turn_limit)
        elif intent.kind == QueryIntentKind.ASK_SURAH_METADATA:
            answer = helpers.postprocess_answer_by_mode(helpers.build_surah_alias_metadata_answer(intent, pertanyaan), "metadata")
        else:
            return None
        return QueryResponse(
            status="success",
            pertanyaan=pertanyaan,
            jawaban_llm=answer,
            referensi=[],
            follow_up="",
            clarification_options=[],
            pesan_moral_grounded="",
            skor_tertinggi=0.0,
        )

    async def _prepare_generation(self, pertanyaan: str, top_k: int, riwayat_percakapan):
        """
        Melakukan orkestrasi pencarian dokumen di Qdrant dan menyusun objek respons awal.
        Tujuan: Menyaring data ayat mentah menjadi referensi bersih, dan meninjau kecocokan threshold sebelum dikirim ke LLM.
        """
        pre_intent = self._get_intent(pertanyaan)
        special = self._build_special_response(pre_intent, pertanyaan, riwayat_percakapan)
        if special:
            return special
        effective_top_k = helpers.resolve_top_k(pre_intent, top_k)
        chunks, skor, intent = await self._retrieve_chunks(
            pertanyaan,
            effective_top_k,
            riwayat_percakapan,
        )
        threshold = self._get_threshold(pertanyaan)
        if not chunks:
            if intent.kind == QueryIntentKind.ASK_QURAN_METADATA and intent.explicit_surah:
                no_data_message = messages.build_quran_metadata_no_data_message(
                    intent.explicit_surah,
                )
            elif intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK and intent.explicit_surah and intent.explicit_ayat is not None:
                no_data_message = messages.build_specific_verse_no_data_message(
                    intent.explicit_surah,
                    intent.explicit_ayat,
                )
            elif intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH and intent.explicit_surah:
                no_data_message = messages.build_surah_tafsir_no_data_message(
                    intent.explicit_surah,
                )
            else:
                no_data_message = messages.NO_DATA_MESSAGE
            return QueryResponse(
                status="success",
                pertanyaan=pertanyaan,
                jawaban_llm=no_data_message,
                referensi=[],
                follow_up=helpers.build_follow_up(intent, []),
                clarification_options=helpers.build_clarification_options(intent, []),
                pesan_moral_grounded="",
                skor_tertinggi=0.0,
            )
        referensi_all = helpers.build_referensi(chunks)[:effective_top_k]
        referensi_user = helpers.select_user_references(intent, pertanyaan, referensi_all)
        if (
            skor >= threshold
            and intent.kind in {QueryIntentKind.ASK_TEMA, QueryIntentKind.ASK_KISAH}
            and len(referensi_user) < 3
        ):
            # Untuk query tematik/kisah yang relevan, tampilkan beberapa kartu
            # agar grounding lintas ayat lebih terlihat oleh pengguna.
            referensi_user = referensi_all[: min(3, len(referensi_all))]
        if intent.kind == QueryIntentKind.ASK_QURAN_METADATA:
            direct_metadata_answer = helpers.build_direct_quran_metadata_answer(
                intent,
                pertanyaan,
                referensi_user or referensi_all,
            )
            if direct_metadata_answer:
                global_metadata_fields = {
                    "jumlah_surah",
                    "jumlah_juz",
                    "jumlah_halaman",
                    "jumlah_ayat_quran",
                }
                requested_metadata_fields = set(intent.requested_metadata_fields or [])
                if not intent.explicit_surah and requested_metadata_fields & global_metadata_fields:
                    metadata_refs = []
                else:
                    metadata_refs = referensi_user or referensi_all[: min(3, len(referensi_all))]
                if helpers.is_refusal_answer(direct_metadata_answer):
                    metadata_refs = []
                return QueryResponse(
                    status="success",
                    pertanyaan=pertanyaan,
                    jawaban_llm=helpers.postprocess_answer_by_mode(direct_metadata_answer, "metadata"),
                    referensi=metadata_refs,
                    follow_up="",
                    clarification_options=[],
                    pesan_moral_grounded="",
                    skor_tertinggi=round(skor, 4),
                )
        if skor < threshold:
            allow_mid_confidence = (
                not self._should_use_out_of_domain_refusal(pertanyaan, intent)
                and not is_sensitive_refusal_query(pertanyaan)
                and self._can_use_mid_confidence_response(intent, skor, threshold)
            )
            if allow_mid_confidence:
                mid_refs = referensi_user or referensi_all[:1]
                logger.info(
                    "Skor %.4f < threshold %.4f (%s) -> mid-confidence",
                    skor,
                    threshold,
                    self._query_kind_label(pertanyaan),
                )
                return QueryResponse(
                    status="success",
                    pertanyaan=pertanyaan,
                    jawaban_llm=helpers.build_mid_confidence_message(
                        pertanyaan=pertanyaan,
                        referensi=mid_refs,
                        score=skor,
                        threshold=threshold,
                    ),
                    # Untuk rujukan dengan relevansi ambang batas (borderline relevance), informasi ayat boleh disebut
                    # di dalam teks jawaban tetapi kartu referensi jangan ditampilkan agar UI tidak terkesan overconfident.
                    referensi=[],
                    follow_up="",
                    clarification_options=helpers.build_clarification_options(intent, []),
                    pesan_moral_grounded="",
                    skor_tertinggi=round(skor, 4),
                )
            logger.info("Skor %.4f < threshold %.4f (%s) -> rejection", skor, threshold, self._query_kind_label(pertanyaan))
            # Jangan tampilkan referensi pada rejection apa pun untuk menghindari
            # rujukan ayat yang misleading atau halusinasi visual bagi pengguna.
            low_refs = []
            refusal_answer, clarification_options = self._build_final_refusal_payload(
                pertanyaan,
                intent,
                skor,
                threshold,
            )
            return QueryResponse(
                status="success",
                pertanyaan=pertanyaan,
                jawaban_llm=refusal_answer,
                referensi=low_refs,
                follow_up=helpers.build_follow_up(intent, low_refs),
                clarification_options=clarification_options,
                pesan_moral_grounded="",
                skor_tertinggi=round(skor, 4),
            )
        return _PreparedResponse(
            intent=intent,
            chunks=chunks,
            referensi_all=referensi_all,
            referensi_user=referensi_user,
            skor=skor,
            threshold=threshold,
            answer_mode=helpers.detect_answer_mode(intent, pertanyaan),
        )

    async def stream_answer(self, pertanyaan: str, top_k: int = 5, riwayat_percakapan: list | None = None):
        """
        Mengekekusi aliran jawaban (streaming) ke client secara bertahap.
        Tujuan: Membaca token LLM per potong dan mengirimkannya melalui Server-Sent Events (SSE) agar UI terasa cepat dan interaktif.
        """
        prepared = await self._prepare_generation(pertanyaan, top_k, riwayat_percakapan)
        if isinstance(prepared, QueryResponse):
            yield {"type": "referensi", "referensi": [r.model_dump() for r in prepared.referensi], "skor_tertinggi": prepared.skor_tertinggi, "pertanyaan": pertanyaan}
            for token in helpers.iter_summary_tokens(prepared.jawaban_llm):
                yield {"type": "token", "content": token}
            yield {"type": "complete", "response": prepared.model_dump()}
            return

        yield {
            "type": "referensi",
            # Kirim empty preview lebih dulu agar UI tidak menampilkan kartu referensi
            # yang belum tervalidasi terhadap jawaban final.
            "referensi": [],
            "is_preview": True,
            "skor_tertinggi": round(prepared.skor, 4),
            "pertanyaan": pertanyaan,
        }

        # Perakitan dokumen teks konteks berdasar konfigurasi limitasi kapasitas karakter
        konteks = helpers.build_context(
            prepared.chunks,
            self._context_limits,
            query_text=pertanyaan,
            enable_extractive_compression=self._enable_context_extractive_compression,
            evidence_sentences_per_field=self._context_evidence_sentences_per_field,
            reorder_for_lost_middle=self._context_reorder_for_lost_middle if prepared.intent.kind != QueryIntentKind.ASK_KISAH else False,
        )
        riwayat = ""
        if self._should_include_history_in_answer_prompt(prepared.intent, riwayat_percakapan):
            riwayat = helpers.build_riwayat(
                riwayat_percakapan,
                self._history_turn_limit,
                self._max_history_item_chars,
                self._max_history_total_chars,
            )
        
        # Eksekusi generator token asinkron dari layer Chat Model
        answer_buffer = []
        async for token in self._llm.stream(
            konteks=konteks,
            pertanyaan=pertanyaan,
            riwayat=riwayat,
            is_first_turn=not bool(riwayat_percakapan),
            answer_mode=prepared.answer_mode,
        ):
            answer_buffer.append(token)
            yield {"type": "token", "content": token}

        # Langkah pascapemrosesan string gabungan buffer token teks jawaban
        final_answer = helpers.postprocess_answer_by_mode(
            helpers.sanitize_llm_output("".join(answer_buffer)),
            prepared.answer_mode,
        ) or messages.NO_DATA_MESSAGE
        final_answer = await self._apply_style_rewrite_if_enabled(
            pertanyaan=pertanyaan,
            answer_mode=prepared.answer_mode,
            jawaban=final_answer,
            referensi=prepared.referensi_user,
            stream_mode=True,
        )
        grounded_override = helpers.build_grounded_answer_override(
            prepared.intent,
            prepared.referensi_user,
        )
        if grounded_override:
            final_answer = helpers.postprocess_answer_by_mode(
                helpers.sanitize_llm_output(grounded_override),
                prepared.answer_mode,
            )

        # Pipeline Pemulihan Kegagalan Kognitif (Refusal Recovery Pipeline) jika LLM kedapatan menolak kueri valid secara sepihak
        if (
            not grounded_override
            and helpers.is_refusal_answer(final_answer)
        ):
            recovery_refs = prepared.referensi_user or prepared.referensi_all[: min(3, len(prepared.referensi_all))]
            can_recover = (
                prepared.skor >= prepared.threshold
                and bool(recovery_refs)
                and not self._should_use_out_of_domain_refusal(pertanyaan, prepared.intent)
                and not is_sensitive_refusal_query(pertanyaan)
                and can_recover  # Evaluasi ulang kondisi flag internal recovery
            )
            if can_recover:
                recovered = self._build_refusal_recovery_answer(
                    prepared.intent,
                    recovery_refs,
                )
                if recovered:
                    final_answer = helpers.postprocess_answer_by_mode(
                        helpers.sanitize_llm_output(recovered),
                        prepared.answer_mode,
                    )
                    prepared = _PreparedResponse(
                        intent=prepared.intent,
                        chunks=prepared.chunks,
                        referensi_all=prepared.referensi_all,
                        referensi_user=recovery_refs,
                        skor=prepared.skor,
                        threshold=prepared.threshold,
                        answer_mode=prepared.answer_mode,
                    )
            if helpers.is_refusal_answer(final_answer):
                prepared = _PreparedResponse(
                    intent=prepared.intent,
                    chunks=prepared.chunks,
                    referensi_all=prepared.referensi_all,
                    referensi_user=[],
                    skor=prepared.skor,
                    threshold=prepared.threshold,
                    answer_mode=prepared.answer_mode,
                )
                final_answer, refusal_clarification_options = self._build_final_refusal_payload(
                    pertanyaan,
                    prepared.intent,
                    prepared.skor,
                    prepared.threshold,
                )
                final_answer = helpers.postprocess_answer_by_mode(
                    helpers.sanitize_llm_output(final_answer),
                    prepared.answer_mode,
                )
            else:
                refusal_clarification_options = helpers.build_clarification_options(
                    prepared.intent,
                    prepared.referensi_user,
                )
        else:
            refusal_clarification_options = helpers.build_clarification_options(
                prepared.intent,
                prepared.referensi_user,
            )

        final_answer = helpers.merge_answer_with_metadata_summary(
            final_answer,
            prepared.intent,
            prepared.referensi_user,
        )

        referensi = prepared.referensi_user
        if not referensi and prepared.referensi_all:
            # Jika jawaban sudah menyebut ayat, pulihkan kartu referensi dari
            # hasil retrieval penuh agar UI tetap konsisten.
            mentioned_keys = helpers.extract_reference_keys_from_text(final_answer)
            if mentioned_keys:
                matched_refs: list[ReferensiItem] = []
                for ref in prepared.referensi_all:
                    ref_key = f"{helpers.normalize_reference_surah_key(ref.surah)}:{ref.ayat}"
                    if ref_key in mentioned_keys:
                        matched_refs.append(ref)
                if matched_refs:
                    referensi = matched_refs[: min(3, len(matched_refs))]
        
        # Guardrail anti-halusinasi: hapus klaim nomor surah/ayat yang tidak ada di referensi aktif
        final_answer = helpers.validate_answer_claims_against_references(
            final_answer, 
            referensi, 
            riwayat_percakapan
        )
        
        # Langkah penyelarasan sitasi penutup rujukan akhir (Citations Footer Grid Mapping)
        referensi = helpers.select_answer_aligned_references(final_answer, referensi, prepared.intent)
        final_answer = helpers.align_answer_citations(final_answer, referensi, prepared.intent)
        # self._answer_cache[cache_key] = final_answer
        
        # Kirimkan paket data final QueryResponse penanda aliran stream berakhir sukses (type complete)
        yield {
            "type": "complete",
            "response": QueryResponse(
                status="success",
                pertanyaan=pertanyaan,
                jawaban_llm=final_answer,
                referensi=referensi,
                follow_up=helpers.build_follow_up(prepared.intent, referensi),
                clarification_options=(
                    refusal_clarification_options
                    if helpers.is_refusal_answer(final_answer)
                    else helpers.build_clarification_options(prepared.intent, referensi)
                ),
                pesan_moral_grounded=helpers.build_pesan_moral_grounded(prepared.intent, referensi),
                skor_tertinggi=round(prepared.skor, 4),
            ).model_dump(),
        }