import logging
from dataclasses import dataclass

from app.config import Settings
from app.models.schemas import QueryResponse, ReferensiItem
from app.services import rag_helpers as helpers
from app.services.embedding_service import EmbeddingService, RetrievedChunk
from app.services.llm_service import LLMService
from app.services.query_intent import QueryIntent, QueryIntentKind, classify_query_intent, normalize_query_text

logger = logging.getLogger(__name__)


class SessionBudgetExceededError(Exception):
    def __init__(self, message: str, *, current_chars: int, max_chars: int) -> None:
        super().__init__(message)
        self.current_chars = current_chars
        self.max_chars = max_chars


@dataclass
class _PreparedResponse:
    intent: QueryIntent
    chunks: list[RetrievedChunk]
    referensi_all: list[ReferensiItem]
    referensi_user: list[ReferensiItem]
    skor: float
    threshold: float
    answer_mode: str


class RAGService:
    _strip_reference_mentions_for_summary = staticmethod(helpers.strip_reference_mentions_for_summary)
    _looks_like_followup_query = staticmethod(helpers.looks_like_followup_query)
    _should_use_history_for_query = staticmethod(helpers.should_use_history_for_query)
    _prioritize_history_references_for_followup = staticmethod(helpers.prioritize_history_references_for_followup)
    _sanitize_llm_output = staticmethod(helpers.sanitize_llm_output)
    _postprocess_answer_by_mode = staticmethod(helpers.postprocess_answer_by_mode)
    _align_answer_citations = staticmethod(helpers.align_answer_citations)
    _select_answer_aligned_references = staticmethod(helpers.select_answer_aligned_references)
    _build_surah_alias_metadata_answer = staticmethod(helpers.build_surah_alias_metadata_answer)
    _iter_summary_tokens = staticmethod(helpers.iter_summary_tokens)

    def __init__(self, embedding_service: EmbeddingService, llm_service: LLMService, settings: Settings) -> None:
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
        self._enable_ambiguous_query_rewrite = settings.rag_enable_ambiguous_query_rewrite
        self._enable_retrieval_escalation = settings.rag_enable_retrieval_escalation
        self._retrieval_borderline_margin = max(0.0, settings.rag_retrieval_borderline_margin)
        self._retrieval_escalation_hnsw_ef = max(0, settings.rag_retrieval_escalation_hnsw_ef)
        self._retrieval_escalation_exact = settings.rag_retrieval_escalation_exact
        self._retrieval_quality_min_hits = max(1, settings.rag_retrieval_quality_min_hits)
        self._retrieval_quality_floor_score = max(0.0, settings.rag_retrieval_quality_floor_score)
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

    @staticmethod
    def _get_intent(pertanyaan: str) -> QueryIntent:
        return classify_query_intent(pertanyaan)

    def _query_kind_label(self, query: str) -> str:
        return helpers.query_kind_label(self._get_intent(query))

    @staticmethod
    def _estimate_session_char_usage(pertanyaan: str, riwayat_percakapan) -> int:
        total_chars = len((pertanyaan or "").strip())
        for item in riwayat_percakapan or []:
            konten = (getattr(item, "konten", "") or "").strip()
            if konten:
                total_chars += len(konten)
        return total_chars

    def ensure_session_budget(self, pertanyaan: str, riwayat_percakapan=None, session_total_chars: int | None = None) -> None:
        total_chars = session_total_chars if session_total_chars and session_total_chars > 0 else self._estimate_session_char_usage(pertanyaan, riwayat_percakapan)
        if total_chars <= self._session_char_budget:
            return
        logger.info("Session budget exceeded: total=%d budget=%d", total_chars, self._session_char_budget)
        raise SessionBudgetExceededError(
            helpers.SESSION_BUDGET_EXCEEDED_MESSAGE,
            current_chars=total_chars,
            max_chars=self._session_char_budget,
        )

    def _get_threshold(self, pertanyaan: str) -> float:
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
        return self._threshold

    def _can_use_mid_confidence_response(self, intent: QueryIntent, skor: float, threshold: float) -> bool:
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

    @staticmethod
    def _merge_chunks_by_key(*chunk_lists: list[RetrievedChunk]) -> list[RetrievedChunk]:
        merged: dict[str, RetrievedChunk] = {}
        for chunk_list in chunk_lists:
            for chunk in chunk_list:
                key = f"{chunk.nama_surah}:{chunk.ayat}"
                if key not in merged or chunk.score > merged[key].score:
                    merged[key] = chunk
        return list(merged.values())

    def _is_ambiguous_query_candidate(self, intent: QueryIntent, riwayat_percakapan) -> bool:
        if not self._enable_ambiguous_query_rewrite:
            return False
        if intent.explicit_surah or intent.explicit_ayat is not None:
            return False
        if intent.kind in {
            QueryIntentKind.ASK_SYSTEM_IDENTITY,
            QueryIntentKind.ASK_CONVERSATION_SUMMARY,
            QueryIntentKind.ASK_SURAH_METADATA,
            QueryIntentKind.ASK_QURAN_METADATA,
        }:
            return False
        if helpers.should_use_history_for_query(intent.normalized_query):
            return True
        # Query non-followup tetap bisa ambigu jika sangat pendek.
        token_count = len([token for token in intent.normalized_query.split() if token])
        return token_count <= 4 and bool(riwayat_percakapan)

    async def _collect_candidate_queries(
        self,
        pertanyaan: str,
        intent: QueryIntent,
        retrieval_query: str,
        riwayat_percakapan,
    ) -> list[str]:
        candidates = [retrieval_query]
        if not self._is_ambiguous_query_candidate(intent, riwayat_percakapan):
            return candidates

        context_hint = (
            f"mode=ambiguity_disambiguation; kind={intent.kind.value}; "
            f"surah={intent.explicit_surah or '-'}; fields={','.join(intent.requested_metadata_fields) or '-'}"
        )
        refined = await self._llm.refine_search_query(pertanyaan, context_hint=context_hint)
        refined = refined.strip()
        if refined and refined not in candidates:
            candidates.append(refined)
        return candidates

    async def _retrieve_with_query(
        self,
        query_text: str,
        top_k: int,
        intent: QueryIntent,
        *,
        search_hnsw_ef: int | None = None,
        exact_search: bool = False,
    ) -> list[RetrievedChunk]:
        overfetch_k = max(top_k * 3, 15)
        if len(intent.explicit_surahs) > 1 and intent.explicit_ayat is None:
            raw: list[RetrievedChunk] = []
            per_surah_k = max(6, overfetch_k // len(intent.explicit_surahs))
            for surah_name in intent.explicit_surahs:
                scoped = await self._embedding.retrieve(
                    query=f"{query_text} surah {surah_name}".strip(),
                    top_k=per_surah_k,
                    surah_name=surah_name,
                    auto_detect_surah=False,
                    search_hnsw_ef=search_hnsw_ef,
                    exact_search=exact_search,
                    per_query_limit=max(per_surah_k * 3, 12),
                )
                raw.extend(scoped)
            return raw

        return await self._embedding.retrieve(
            query=query_text,
            top_k=overfetch_k,
            surah_name=intent.explicit_surah,
            ayat_number=intent.explicit_ayat,
            auto_detect_surah=False,
            search_hnsw_ef=search_hnsw_ef,
            exact_search=exact_search,
            per_query_limit=max(overfetch_k * 2, 18),
        )

    def _needs_retrieval_escalation(
        self,
        intent: QueryIntent,
        top_score: float,
        threshold: float,
    ) -> bool:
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

    def _is_poor_retrieval_quality(self, chunks: list[RetrievedChunk], top_score: float, threshold: float) -> bool:
        if not chunks:
            return True
        quality_floor = max(self._retrieval_quality_floor_score, threshold - self._retrieval_borderline_margin)
        strong_hits = sum(1 for chunk in chunks if chunk.score >= quality_floor)
        if strong_hits >= self._retrieval_quality_min_hits:
            return False
        return top_score < threshold

    async def _apply_style_rewrite_if_enabled(
        self,
        pertanyaan: str,
        answer_mode: str,
        jawaban: str,
        referensi: list[ReferensiItem],
        *,
        stream_mode: bool = False,
    ) -> str:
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

    async def _build_history_aware_retrieval_query(self, intent: QueryIntent, riwayat_percakapan) -> str:
        base_query = intent.retrieval_query.strip()
        if not riwayat_percakapan or intent.explicit_surah or intent.explicit_ayat is not None:
            return base_query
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
        return rewritten if rewritten and rewritten != base_query else f"{base_query} konteks percakapan sebelumnya: {anchor}".strip()

    async def _refine_retrieval_query_if_needed(self, pertanyaan: str, intent: QueryIntent, top_score: float, threshold: float) -> str:
        if top_score >= threshold or intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK:
            return intent.retrieval_query
        context_hint = (
            f"kind={intent.kind.value}; "
            f"fields={','.join(intent.requested_metadata_fields) or '-'}; "
            f"surah={','.join(intent.explicit_surahs) or intent.explicit_surah or '-'}"
        )
        refined = await self._llm.refine_search_query(pertanyaan, context_hint=context_hint)
        return refined or intent.retrieval_query

    def _build_answer_cache_key(self, pertanyaan: str, referensi: list[ReferensiItem], riwayat: str) -> str:
        intent = self._get_intent(pertanyaan)
        ref_signature = helpers.build_reference_signature(referensi)
        return f"{intent.normalized_query}||{ref_signature}||{normalize_query_text(riwayat)}"

    async def _retrieve_chunks(self, pertanyaan: str, top_k: int, riwayat_percakapan=None):
        intent = self._get_intent(pertanyaan)
        retrieval_query = await self._build_history_aware_retrieval_query(intent, riwayat_percakapan)
        threshold = self._get_threshold(pertanyaan)
        candidate_queries = await self._collect_candidate_queries(
            pertanyaan,
            intent,
            retrieval_query,
            riwayat_percakapan,
        )
        raw: list[RetrievedChunk] = []
        for query_text in candidate_queries:
            retrieved = await self._retrieve_with_query(query_text, top_k, intent)
            raw = self._merge_chunks_by_key(raw, retrieved)

        if not raw:
            refined_query = await self._refine_retrieval_query_if_needed(pertanyaan, intent, 0.0, threshold)
            if refined_query and refined_query != retrieval_query:
                refined_raw = await self._retrieve_with_query(refined_query, top_k, intent)
                raw = self._merge_chunks_by_key(raw, refined_raw)
        if not raw:
            return [], 0.0, intent

        top_score = max(chunk.score for chunk in raw)
        refined_query = await self._refine_retrieval_query_if_needed(pertanyaan, intent, top_score, threshold)
        if refined_query and refined_query != retrieval_query:
            refined_raw = await self._retrieve_with_query(refined_query, top_k, intent)
            raw = self._merge_chunks_by_key(raw, refined_raw)
            top_score = max(chunk.score for chunk in raw)

        if self._needs_retrieval_escalation(intent, top_score, threshold):
            escalated = await self._retrieve_with_query(
                candidate_queries[0],
                top_k,
                intent,
                search_hnsw_ef=self._retrieval_escalation_hnsw_ef or None,
                exact_search=self._retrieval_escalation_exact,
            )
            raw = self._merge_chunks_by_key(raw, escalated)
            top_score = max(chunk.score for chunk in raw)

        if self._is_poor_retrieval_quality(raw, top_score, threshold):
            quality_hint = (
                f"mode=quality_gate_retry; kind={intent.kind.value}; "
                f"top_score={top_score:.4f}; threshold={threshold:.4f}; "
                f"surah={intent.explicit_surah or '-'}; "
                f"fields={','.join(intent.requested_metadata_fields) or '-'}"
            )
            retry_query = await self._llm.refine_search_query(pertanyaan, context_hint=quality_hint)
            retry_query = retry_query.strip()
            if retry_query and retry_query not in candidate_queries:
                retry_chunks = await self._retrieve_with_query(
                    retry_query,
                    top_k,
                    intent,
                    search_hnsw_ef=self._retrieval_escalation_hnsw_ef or None,
                    exact_search=False,
                )
                raw = self._merge_chunks_by_key(raw, retry_chunks)
                top_score = max(chunk.score for chunk in raw) if raw else 0.0

        chunks = helpers.deduplicate_chunks(raw)
        scoped_chunks = helpers.filter_chunks_by_intent(chunks, intent)
        if scoped_chunks:
            chunks = scoped_chunks
        chunks = helpers.prioritize_history_references_for_followup(chunks, intent, riwayat_percakapan)
        chunks.sort(key=lambda item: item.score, reverse=True)
        return helpers.balance_multi_surah_chunks(chunks, intent, top_k), top_score, intent

    def _build_special_response(self, intent: QueryIntent, pertanyaan: str, riwayat_percakapan):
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
        pre_intent = self._get_intent(pertanyaan)
        special = self._build_special_response(pre_intent, pertanyaan, riwayat_percakapan)
        if special:
            return special
        effective_top_k = helpers.resolve_top_k(pre_intent, top_k)
        chunks, skor, intent = await self._retrieve_chunks(pertanyaan, effective_top_k, riwayat_percakapan)
        if not chunks:
            return QueryResponse(
                status="success",
                pertanyaan=pertanyaan,
                jawaban_llm=helpers.NO_DATA_MESSAGE,
                referensi=[],
                follow_up=helpers.build_follow_up(intent, []),
                clarification_options=helpers.build_clarification_options(intent, []),
                pesan_moral_grounded="",
                skor_tertinggi=0.0,
            )
        referensi_all = helpers.build_referensi(chunks)[:effective_top_k]
        referensi_user = helpers.select_user_references(intent, pertanyaan, referensi_all)
        threshold = self._get_threshold(pertanyaan)
        if skor < threshold:
            if self._can_use_mid_confidence_response(intent, skor, threshold):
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
                    referensi=mid_refs,
                    follow_up=helpers.build_mid_confidence_follow_up(mid_refs),
                    clarification_options=helpers.build_clarification_options(intent, mid_refs),
                    pesan_moral_grounded=helpers.build_pesan_moral_grounded(intent, mid_refs),
                    skor_tertinggi=round(skor, 4),
                )
            logger.info("Skor %.4f < threshold %.4f (%s) -> rejection", skor, threshold, self._query_kind_label(pertanyaan))
            low_refs = referensi_user or referensi_all[:1]
            return QueryResponse(
                status="success",
                pertanyaan=pertanyaan,
                jawaban_llm=helpers.build_low_confidence_message(
                    intent=intent,
                    pertanyaan=pertanyaan,
                    referensi=low_refs,
                    score=skor,
                    threshold=threshold,
                ),
                referensi=[],
                follow_up=helpers.build_follow_up(intent, []),
                clarification_options=helpers.build_clarification_options(intent, []),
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

    async def answer(self, pertanyaan: str, top_k: int = 5, riwayat_percakapan: list | None = None) -> QueryResponse:
        prepared = await self._prepare_generation(pertanyaan, top_k, riwayat_percakapan)
        if isinstance(prepared, QueryResponse):
            return prepared

        konteks = helpers.build_context(
            prepared.chunks,
            self._context_limits,
            query_text=pertanyaan,
            enable_extractive_compression=self._enable_context_extractive_compression,
            evidence_sentences_per_field=self._context_evidence_sentences_per_field,
            reorder_for_lost_middle=self._context_reorder_for_lost_middle,
        )
        riwayat = helpers.build_riwayat(riwayat_percakapan, self._history_turn_limit, self._max_history_item_chars, self._max_history_total_chars)
        cache_key = self._build_answer_cache_key(pertanyaan, prepared.referensi_all, riwayat)
        cached_answer = self._answer_cache.get(cache_key)
        if cached_answer:
            cached_refs = prepared.referensi_user
            return QueryResponse(
                status="success",
                pertanyaan=pertanyaan,
                jawaban_llm=cached_answer,
                referensi=cached_refs,
                follow_up=helpers.build_follow_up(prepared.intent, cached_refs),
                clarification_options=helpers.build_clarification_options(prepared.intent, cached_refs),
                pesan_moral_grounded=helpers.build_pesan_moral_grounded(prepared.intent, cached_refs),
                skor_tertinggi=round(prepared.skor, 4),
            )

        jawaban = await self._llm.generate(
            konteks=konteks,
            pertanyaan=pertanyaan,
            riwayat=riwayat,
            is_first_turn=not bool(riwayat_percakapan),
            answer_mode=prepared.answer_mode,
        )
        jawaban = helpers.postprocess_answer_by_mode(
            helpers.sanitize_llm_output(jawaban),
            prepared.answer_mode,
        ) or helpers.NO_DATA_MESSAGE
        jawaban = await self._apply_style_rewrite_if_enabled(
            pertanyaan=pertanyaan,
            answer_mode=prepared.answer_mode,
            jawaban=jawaban,
            referensi=prepared.referensi_user,
            stream_mode=False,
        )
        referensi = [] if helpers.is_refusal_answer(jawaban) else prepared.referensi_user
        referensi = helpers.select_answer_aligned_references(jawaban, referensi, prepared.intent)
        jawaban = helpers.align_answer_citations(jawaban, referensi, prepared.intent)
        self._answer_cache[cache_key] = jawaban

        return QueryResponse(
            status="success",
            pertanyaan=pertanyaan,
            jawaban_llm=jawaban,
            referensi=referensi,
            follow_up=helpers.build_follow_up(prepared.intent, referensi),
            clarification_options=helpers.build_clarification_options(prepared.intent, referensi),
            pesan_moral_grounded=helpers.build_pesan_moral_grounded(prepared.intent, referensi),
            skor_tertinggi=round(prepared.skor, 4),
        )

    async def stream_answer(self, pertanyaan: str, top_k: int = 5, riwayat_percakapan: list | None = None):
        prepared = await self._prepare_generation(pertanyaan, top_k, riwayat_percakapan)
        if isinstance(prepared, QueryResponse):
            yield {"type": "referensi", "referensi": [r.model_dump() for r in prepared.referensi], "skor_tertinggi": prepared.skor_tertinggi, "pertanyaan": pertanyaan}
            for token in helpers.iter_summary_tokens(prepared.jawaban_llm):
                yield {"type": "token", "content": token}
            yield {"type": "complete", "response": prepared.model_dump()}
            return

        yield {
            "type": "referensi",
            "referensi": [ref.model_dump() for ref in prepared.referensi_user],
            "skor_tertinggi": round(prepared.skor, 4),
            "pertanyaan": pertanyaan,
        }

        konteks = helpers.build_context(
            prepared.chunks,
            self._context_limits,
            query_text=pertanyaan,
            enable_extractive_compression=self._enable_context_extractive_compression,
            evidence_sentences_per_field=self._context_evidence_sentences_per_field,
            reorder_for_lost_middle=self._context_reorder_for_lost_middle,
        )
        riwayat = helpers.build_riwayat(riwayat_percakapan, self._history_turn_limit, self._max_history_item_chars, self._max_history_total_chars)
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

        final_answer = helpers.postprocess_answer_by_mode(
            helpers.sanitize_llm_output("".join(answer_buffer)),
            prepared.answer_mode,
        ) or helpers.NO_DATA_MESSAGE
        final_answer = await self._apply_style_rewrite_if_enabled(
            pertanyaan=pertanyaan,
            answer_mode=prepared.answer_mode,
            jawaban=final_answer,
            referensi=prepared.referensi_user,
            stream_mode=True,
        )
        referensi = [] if helpers.is_refusal_answer(final_answer) else prepared.referensi_user
        referensi = helpers.select_answer_aligned_references(final_answer, referensi, prepared.intent)
        final_answer = helpers.align_answer_citations(final_answer, referensi, prepared.intent)
        yield {
            "type": "complete",
            "response": QueryResponse(
                status="success",
                pertanyaan=pertanyaan,
                jawaban_llm=final_answer,
                referensi=referensi,
                follow_up=helpers.build_follow_up(prepared.intent, referensi),
                clarification_options=helpers.build_clarification_options(prepared.intent, referensi),
                pesan_moral_grounded=helpers.build_pesan_moral_grounded(prepared.intent, referensi),
                skor_tertinggi=round(prepared.skor, 4),
            ).model_dump(),
        }
