"""
Why: File ini berfungsi sebagai koordinator khusus untuk fase "Retrieval" (pengambilan dokumen). Memisahkan logika pencarian yang kompleks (escalation, query rewriting, quality gate) dari RAGService.
Kegunaan & Manfaat: Membuat sistem pengambilan ayat lebih cerdas dan tahan banting (resilient) dengan mencoba berbagai strategi (fuzzy search, exact match) ketika hasil pencarian awal kurang memuaskan, guna meminimalkan false-negative.

Referensi & Dependensi:
- Qdrant Search API: https://qdrant.tech/documentation/concepts/search/
"""

import logging
import re
from dataclasses import dataclass

from app.services import rag_helpers as helpers
from app.services.embedding_service import EmbeddingService, RetrievedChunk
from app.services.llm_service import LLMService
from app.services.query_intent import QueryIntent, QueryIntentKind

logger = logging.getLogger(__name__)

_FOCUS_TOKEN_STOPWORDS = {
    "apa",
    "siapa",
    "bagaimana",
    "mengapa",
    "kenapa",
    "jelaskan",
    "tolong",
    "dalam",
    "tentang",
    "yang",
    "dan",
    "atau",
    "untuk",
    "dengan",
    "menurut",
    "pada",
    "itu",
    "ini",
    "al",
    "quran",
    "alquran",
    "surah",
    "surat",
    "ayat",
    "hukum",
    "tafsir",
    "tema",
    "kisah",
    "perilaku",
    "kepada",
    "terhadap",
    "memandang",
}

_SEMANTIC_FOCUS_PATTERNS: dict[str, str] = {
    "riba": r"\b(riba|bunga|ribawi)\b",
    "mencuri": r"\b(mencuri|pencuri|pencurian|curi|maling|potong)\b",
    "orang_tua": r"\b(orang tua|kedua orang tua|ibu bapak|ayah ibu|walidain|ayah|ibu)\b",
    "durhaka_orang_tua": (
        r"\b(durhaka|membangkang|membentak|menyakiti|ah kepada orang tua|"
        r"berbakti|berbuat baik|lemah lembut)\b"
    ),
}


@dataclass(frozen=True)
class RetrievalConfig:
    enable_ambiguous_query_rewrite: bool
    enable_retrieval_escalation: bool
    enable_semantic_theme_bridge: bool
    semantic_theme_bridge_max_candidates: int
    retrieval_borderline_margin: float
    retrieval_escalation_hnsw_ef: int
    retrieval_escalation_exact: bool
    retrieval_quality_min_hits: int
    retrieval_quality_floor_score: float
    followup_history_turn_limit: int
    followup_history_item_chars: int
    followup_history_total_chars: int
    followup_rewrite_max_chars: int


class RetrievalCoordinator:
    """Mengelola seluruh alur retrieval agar RAGService tetap ringkas."""

    def __init__(
        self,
        *,
        embedding_service: EmbeddingService,
        llm_service: LLMService,
        config: RetrievalConfig,
    ) -> None:
        """
        Inisialisasi sub-sistem retrieval.
        Tujuan: Membawa dependency model dan batas parameter pencarian agar tidak tercampur dengan logic endpoint.
        """
        self._embedding = embedding_service
        self._llm = llm_service
        self._cfg = config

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
        """
        Mendeteksi apakah pertanyaan terlalu pendek/rancu untuk semantic search.
        Tujuan: Menjadi trigger untuk memanggil LLM query rewriting jika kalimat pertanyaan butuh diperjelas.
        """
        if not self._cfg.enable_ambiguous_query_rewrite:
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
        token_count = len([token for token in intent.normalized_query.split() if token])
        if token_count <= 4 and bool(riwayat_percakapan):
            return True
        return (
            intent.kind == QueryIntentKind.ASK_TEMA
            and self._contains_implicit_thematic_signal(intent.normalized_query)
        )

    @staticmethod
    def _contains_implicit_thematic_signal(normalized_query: str) -> bool:
        query = normalized_query or ""
        if not query:
            return False
        # Frasa relasional ini sering muncul pada kueri implisit yang tidak menyebut ayat secara eksplisit.
        relation_signal = bool(
            re.search(
                r"\b(meskipun|meski|walaupun|walau|tetap|namun|sedangkan|padahal|"
                r"ketika|saat|sudah|masih)\b",
                query,
            )
        )
        domain_signal = bool(
            re.search(
                r"\b(ayat|al quran|quran|tafsir|hikmah|hukum|perempuan|wanita|"
                r"kerja|bekerja|usaha|ikhtiar|lelah|sabar|ujian)\b",
                query,
            )
        )
        return relation_signal and domain_signal

    @staticmethod
    def _has_deictic_surah_marker(normalized_query: str) -> bool:
        return bool(
            re.search(
                r"\b(?:surah|surat|ayat)\s+(?:ini|itu|tersebut)\b",
                normalized_query or "",
            )
        )

    def _resolve_contextual_surah_name(
        self,
        intent: QueryIntent,
        riwayat_percakapan,
    ) -> str | None:
        """
        Mengambil nama surah dari riwayat percakapan.
        Tujuan: Melengkapi query follow-up seperti "ayat 5 nya gimana?" menjadi merujuk ke surah spesifik sebelumnya.
        """
        if intent.explicit_surah or intent.explicit_ayat is None or not riwayat_percakapan:
            return None
        if not (
            self._has_deictic_surah_marker(intent.normalized_query)
            or helpers.should_use_history_for_query(intent.normalized_query)
        ):
            return None
        surah_name = helpers.extract_last_surah_mention(
            riwayat_percakapan,
            scan_items=self._cfg.followup_history_turn_limit,
        )
        return surah_name or None

    async def _collect_candidate_queries(
        self,
        pertanyaan: str,
        intent: QueryIntent,
        retrieval_query: str,
        riwayat_percakapan,
    ) -> list[str]:
        """
        Membuat beberapa variasi query (termasuk hasil rewrite LLM).
        Tujuan: Memperbesar peluang pencarian menangkap ayat yang sesuai jika query awal tidak cukup kaya fitur.
        """
        candidates = [retrieval_query]
        if self._cfg.enable_semantic_theme_bridge:
            bridge_candidates = self._build_semantic_theme_candidates(intent)
            max_bridge = max(0, self._cfg.semantic_theme_bridge_max_candidates)
            if max_bridge:
                bridge_candidates = bridge_candidates[:max_bridge]
            for semantic_query in bridge_candidates:
                if semantic_query not in candidates:
                    candidates.append(semantic_query)
        if not self._is_ambiguous_query_candidate(intent, riwayat_percakapan):
            return candidates

        implicit_hint = "implicit_thematic" if self._contains_implicit_thematic_signal(intent.normalized_query) else "none"
        context_hint = (
            f"mode=ambiguity_disambiguation; kind={intent.kind.value}; "
            f"surah={intent.explicit_surah or '-'}; fields={','.join(intent.requested_metadata_fields) or '-'}; "
            f"implicit={implicit_hint}"
        )
        refined = await self._llm.refine_search_query(pertanyaan, context_hint=context_hint)
        refined = refined.strip()
        if refined and refined not in candidates:
            candidates.append(refined)
        return candidates

    @staticmethod
    def _build_semantic_theme_candidates(intent: QueryIntent) -> list[str]:
        """
        Menambahkan jangkar semantik untuk query tematik yang sangat implisit.
        Tujuan: Mengurangi false-negative saat istilah pengguna tidak muncul eksplisit di redaksi ayat.
        """
        if (
            intent.kind != QueryIntentKind.ASK_TEMA
            or intent.explicit_surah
            or intent.explicit_ayat is not None
        ):
            return []

        normalized = intent.normalized_query or ""
        if not normalized:
            return []

        has_women_signal = bool(re.search(r"\b(perempuan|wanita|ibu|muslimah)\b", normalized))
        has_men_signal = bool(re.search(r"\b(laki laki|pria|lelaki|suami)\b", normalized))
        has_work_signal = bool(
            re.search(r"\b(kerja|bekerja|ikhtiar|usaha|beramal|nafkah)\b", normalized)
        )
        has_fatigue_signal = bool(re.search(r"\b(lelah|letih|capek|kelelahan)\b", normalized))
        has_hardship_signal = bool(re.search(r"\b(sulit|kesulitan|berat|ujian|cobaan)\b", normalized))
        has_patience_signal = bool(re.search(r"\b(sabar|tabah|teguh)\b", normalized))
        has_parent_signal = bool(
            re.search(
                r"\b(orang tua|ayah|ibu|ibu bapak|ayah ibu|walidain|kedua orang tua)\b",
                normalized,
            )
        )
        has_disobedience_signal = bool(
            re.search(
                r"\b(durhaka|membangkang|membentak|menyakiti|ah kepada orang tua)\b",
                normalized,
            )
        )

        candidates: list[str] = []

        if has_work_signal:
            candidates.extend(
                [
                    "setiap manusia memperoleh apa yang diusahakan",
                    "Allah tidak menyia nyiakan amal orang beriman",
                ]
            )
        if has_women_signal or has_men_signal:
            candidates.extend(
                [
                    "amal saleh laki laki dan perempuan beriman balasan tidak dizalimi",
                    "mukmin laki laki dan perempuan Allah sediakan ampunan dan pahala besar",
                ]
            )
        if has_fatigue_signal or has_hardship_signal:
            candidates.extend(
                [
                    "Allah tidak membebani seseorang melampaui kesanggupannya",
                    "bersama kesulitan ada kemudahan",
                ]
            )
        if has_patience_signal or has_fatigue_signal or has_hardship_signal:
            candidates.append("Allah bersama orang orang yang sabar")
        if has_parent_signal:
            candidates.extend(
                [
                    "berbuat baik kepada kedua orang tua dan berkata lemah lembut",
                    "bersyukur kepada Allah dan kepada kedua orang tua",
                ]
            )
        if has_parent_signal and has_disobedience_signal:
            candidates.extend(
                [
                    "larangan berkata ah kepada kedua orang tua dan perintah berbuat mulia",
                    "larangan durhaka kepada orang tua dan perintah berbakti",
                    "jangan berkata ah kepada kedua orang tua dan ucapkan perkataan mulia",
                    "berbuat baik kepada kedua orang tua ibu mengandung dan menyapih",
                    "wahai tuhanku sayangilah kedua orang tua sebagaimana mereka mendidikku",
                ]
            )

        unique_candidates: list[str] = []
        for candidate in candidates:
            if candidate and candidate not in unique_candidates:
                unique_candidates.append(candidate)
        return unique_candidates

    async def _retrieve_with_query(
        self,
        query_text: str,
        top_k: int,
        intent: QueryIntent,
        contextual_surah_name: str | None = None,
        *,
        search_hnsw_ef: int | None = None,
        exact_search: bool = False,
    ) -> list[RetrievedChunk]:
        """
        Melakukan pencarian ke Vector DB dengan satu query tunggal.
        Tujuan: Mendukung filter spesifik (surah/ayat) dan parameter hnsw_ef dinamis.
        """
        overfetch_k = max(top_k * 3, 15)
        effective_surah_name = intent.explicit_surah or contextual_surah_name
        if len(intent.explicit_ayat_range) > 1 and intent.explicit_surah:
            raw: list[RetrievedChunk] = []
            for ayat_number in intent.explicit_ayat_range:
                scoped = await self._embedding.retrieve(
                    query=f"{query_text} surah {intent.explicit_surah} ayat {ayat_number}".strip(),
                    top_k=max(3, top_k),
                    surah_name=intent.explicit_surah,
                    ayat_number=ayat_number,
                    auto_detect_surah=False,
                    search_hnsw_ef=search_hnsw_ef,
                    exact_search=exact_search,
                    per_query_limit=6,
                )
                raw.extend(scoped)
            return raw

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
            surah_name=effective_surah_name,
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
        """
        Mengecek apakah skor hasil pencarian berada di ambang batas (borderline).
        Tujuan: Memutuskan apakah perlu melakukan pencarian ulang dengan resource yang lebih intensif (escalation).
        """
        if not self._cfg.enable_retrieval_escalation:
            return False
        if intent.kind in {
            QueryIntentKind.ASK_SYSTEM_IDENTITY,
            QueryIntentKind.ASK_CONVERSATION_SUMMARY,
            QueryIntentKind.ASK_SURAH_METADATA,
            QueryIntentKind.ASK_QURAN_METADATA,
            QueryIntentKind.ASK_AYAT_SPESIFIK,
        }:
            return False
        low = max(0.0, threshold - self._cfg.retrieval_borderline_margin)
        high = threshold + self._cfg.retrieval_borderline_margin
        return low <= top_score <= high

    def _is_poor_retrieval_quality(
        self,
        chunks: list[RetrievedChunk],
        top_score: float,
        threshold: float,
        intent: QueryIntent,
    ) -> bool:
        """
        Mengevaluasi kualitas set dokumen hasil pencarian.
        Tujuan: Memicu quality-gate retry jika sistem gagal menemukan satu pun ayat yang cukup relevan.
        """
        if not chunks:
            return True
        quality_floor = max(
            self._cfg.retrieval_quality_floor_score,
            threshold - self._cfg.retrieval_borderline_margin,
        )
        strong_hits = sum(1 for chunk in chunks if chunk.score >= quality_floor)
        if strong_hits >= self._cfg.retrieval_quality_min_hits:
            # Skor tinggi saja belum cukup: pastikan topik inti kueri juga
            # benar-benar muncul pada kandidat ayat agar tidak terjadi
            # semantic drift (contoh: kueri "riba" tetapi hit teratas membahas tema lain).
            if self._has_focus_keyword_mismatch(chunks, intent):
                return True
            return False
        return top_score < threshold

    @staticmethod
    def _extract_focus_keywords(normalized_query: str) -> set[str]:
        tokens = set(re.findall(r"[a-z0-9']{3,}", normalized_query or ""))
        keywords: set[str] = set()
        for token in tokens:
            if token in _FOCUS_TOKEN_STOPWORDS:
                continue
            keywords.add(token.replace("'", ""))
        return keywords

    @staticmethod
    def _chunk_searchable_text(chunk: RetrievedChunk) -> str:
        return (
            (
                (chunk.nama_surah or "")
                + " "
                + (chunk.terjemahan or "")
                + " "
                + (chunk.tafsir_wajiz or "")
                + " "
                + (getattr(chunk, "tafsir_tahlili", "") or "")[:280]
            ).lower()
        )

    def _semantic_focus_patterns_for_query(self, normalized_query: str) -> list[str]:
        patterns: list[str] = []
        query = normalized_query or ""
        if re.search(r"\briba\b", query):
            patterns.append(_SEMANTIC_FOCUS_PATTERNS["riba"])
        if re.search(r"\b(mencuri|pencuri|curi|maling)\b", query):
            patterns.append(_SEMANTIC_FOCUS_PATTERNS["mencuri"])
        if re.search(r"\b(orang tua|ayah|ibu|walidain|kedua orang tua)\b", query):
            patterns.append(_SEMANTIC_FOCUS_PATTERNS["orang_tua"])
        if (
            re.search(r"\b(orang tua|ayah|ibu|walidain|kedua orang tua)\b", query)
            and re.search(r"\b(durhaka|membangkang|membentak|menyakiti|ah)\b", query)
        ):
            patterns.append(_SEMANTIC_FOCUS_PATTERNS["durhaka_orang_tua"])
        return patterns

    def _chunk_matches_focus_patterns(
        self,
        chunk: RetrievedChunk,
        patterns: list[str],
    ) -> bool:
        text = self._chunk_searchable_text(chunk)
        return all(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)

    def _chunk_focus_rank(
        self,
        chunk: RetrievedChunk,
        intent: QueryIntent,
    ) -> tuple[float, float, float]:
        text = self._chunk_searchable_text(chunk)
        patterns = self._semantic_focus_patterns_for_query(intent.normalized_query)
        pattern_hits = sum(
            1 for pattern in patterns if re.search(pattern, text, flags=re.IGNORECASE)
        )
        focus_keywords = self._extract_focus_keywords(intent.normalized_query)
        keyword_hits = sum(
            1 for keyword in focus_keywords if re.search(rf"\b{re.escape(keyword)}\b", text)
        )
        return (
            float(pattern_hits),
            float(keyword_hits),
            float(chunk.score),
        )

    def _has_focus_keyword_mismatch(
        self,
        chunks: list[RetrievedChunk],
        intent: QueryIntent,
    ) -> bool:
        if not chunks:
            return True
        focus_keywords = self._extract_focus_keywords(intent.normalized_query)
        if not focus_keywords:
            return False

        searchable_text = " ".join(
            self._chunk_searchable_text(chunk)
            for chunk in chunks[: min(5, len(chunks))]
        )
        if not searchable_text.strip():
            return False

        semantic_patterns = self._semantic_focus_patterns_for_query(intent.normalized_query)
        if semantic_patterns:
            if any(
                not re.search(pattern, searchable_text, flags=re.IGNORECASE)
                for pattern in semantic_patterns
            ):
                return True
            if not any(
                self._chunk_matches_focus_patterns(chunk, semantic_patterns)
                for chunk in chunks[: min(5, len(chunks))]
            ):
                return True

        matched = sum(
            1 for keyword in focus_keywords if re.search(rf"\b{re.escape(keyword)}\b", searchable_text)
        )
        required = 1 if len(focus_keywords) <= 3 else 2
        return matched < required

    async def _build_history_aware_retrieval_query(
        self,
        intent: QueryIntent,
        riwayat_percakapan,
        contextual_surah_name: str | None = None,
    ) -> str:
        """
        Menyambung konteks masa lalu dengan pertanyaan saat ini.
        Tujuan: Menghasilkan query final yang kuat untuk pencarian dokumen berdasar percakapan historis.
        """
        base_query = intent.retrieval_query.strip()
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
            max_items=self._cfg.followup_history_turn_limit,
            max_item_chars=self._cfg.followup_history_item_chars,
        )
        if not anchor:
            return base_query

        history_window = helpers.build_recent_history_window(
            riwayat_percakapan,
            max_items=self._cfg.followup_history_turn_limit,
            max_item_chars=self._cfg.followup_history_item_chars,
            max_total_chars=self._cfg.followup_history_total_chars,
        )
        rewritten = await self._llm.rewrite_followup_query(
            query=base_query,
            conversation_history=history_window,
            max_history_chars=self._cfg.followup_rewrite_max_chars,
        )
        rewritten = rewritten.strip()
        topic_keywords = helpers.extract_history_topic_keywords(
            riwayat_percakapan,
            max_items=self._cfg.followup_history_turn_limit,
            max_keywords=4,
        )
        if rewritten and rewritten != base_query:
            if topic_keywords and not any(token in rewritten for token in topic_keywords[:2]):
                rewritten = f"{rewritten} {' '.join(topic_keywords[:2])}".strip()
            return rewritten
        # Hanya append history context jika query memang detected follow-up.
        # Mencegah "topic stickiness" di mana topik baru terkontaminasi keyword lama.
        if helpers.looks_like_followup_query(intent.normalized_query):
            if topic_keywords:
                return (
                    f"{base_query} {' '.join(topic_keywords)} "
                    f"konteks percakapan sebelumnya: {anchor}"
                ).strip()
            return f"{base_query} konteks percakapan sebelumnya: {anchor}".strip()
        return base_query

    async def _refine_retrieval_query_if_needed(
        self,
        pertanyaan: str,
        intent: QueryIntent,
        top_score: float,
        threshold: float,
    ) -> str:
        """
        Meminta LLM memperbaiki query secara instan jika hasil awal buruk.
        Tujuan: Menambah lapisan adaptasi semantic search sebelum sistem benar-benar gagal menjawab.
        """
        if top_score >= threshold or intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK:
            return intent.retrieval_query
        context_hint = (
            f"kind={intent.kind.value}; "
            f"fields={','.join(intent.requested_metadata_fields) or '-'}; "
            f"surah={','.join(intent.explicit_surahs) or intent.explicit_surah or '-'}"
        )
        refined = await self._llm.refine_search_query(pertanyaan, context_hint=context_hint)
        return refined or intent.retrieval_query

    async def retrieve_chunks(
        self,
        *,
        pertanyaan: str,
        top_k: int,
        riwayat_percakapan,
        intent: QueryIntent,
        threshold: float,
    ) -> tuple[list[RetrievedChunk], float]:
        """
        Orkestrasi utama pencarian dokumen.
        Tujuan: Menjalankan siklus retrieval awal, evaluasi, eskalasi (jika perlu), dan penyaringan hasil akhir menjadi sekumpulan kandidat ayat.
        """
        contextual_surah_name = self._resolve_contextual_surah_name(intent, riwayat_percakapan)
        retrieval_query = await self._build_history_aware_retrieval_query(
            intent,
            riwayat_percakapan,
            contextual_surah_name=contextual_surah_name,
        )
        candidate_queries = await self._collect_candidate_queries(
            pertanyaan,
            intent,
            retrieval_query,
            riwayat_percakapan,
        )
        raw: list[RetrievedChunk] = []
        for query_text in candidate_queries:
            retrieved = await self._retrieve_with_query(
                query_text,
                top_k,
                intent,
                contextual_surah_name=contextual_surah_name,
            )
            raw = self._merge_chunks_by_key(raw, retrieved)

        if not raw:
            refined_query = await self._refine_retrieval_query_if_needed(pertanyaan, intent, 0.0, threshold)
            if refined_query and refined_query != retrieval_query:
                refined_raw = await self._retrieve_with_query(
                    refined_query,
                    top_k,
                    intent,
                    contextual_surah_name=contextual_surah_name,
                )
                raw = self._merge_chunks_by_key(raw, refined_raw)
        if not raw:
            return [], 0.0

        top_score = max(chunk.score for chunk in raw)
        refined_query = await self._refine_retrieval_query_if_needed(pertanyaan, intent, top_score, threshold)
        if refined_query and refined_query != retrieval_query:
            refined_raw = await self._retrieve_with_query(
                refined_query,
                top_k,
                intent,
                contextual_surah_name=contextual_surah_name,
            )
            raw = self._merge_chunks_by_key(raw, refined_raw)
            top_score = max(chunk.score for chunk in raw)

        if self._needs_retrieval_escalation(intent, top_score, threshold):
            escalated = await self._retrieve_with_query(
                candidate_queries[0],
                top_k,
                intent,
                contextual_surah_name=contextual_surah_name,
                search_hnsw_ef=self._cfg.retrieval_escalation_hnsw_ef or None,
                exact_search=self._cfg.retrieval_escalation_exact,
            )
            raw = self._merge_chunks_by_key(raw, escalated)
            top_score = max(chunk.score for chunk in raw)

        if self._is_poor_retrieval_quality(raw, top_score, threshold, intent):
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
                    contextual_surah_name=contextual_surah_name,
                    search_hnsw_ef=self._cfg.retrieval_escalation_hnsw_ef or None,
                    exact_search=False,
                )
                raw = self._merge_chunks_by_key(raw, retry_chunks)
                top_score = max(chunk.score for chunk in raw) if raw else 0.0

        chunks = helpers.deduplicate_chunks(raw)
        scoped_chunks = helpers.filter_chunks_by_intent(chunks, intent)
        if scoped_chunks:
            chunks = scoped_chunks
        chunks = helpers.prioritize_history_references_for_followup(chunks, intent, riwayat_percakapan)
        chunks.sort(key=lambda item: self._chunk_focus_rank(item, intent), reverse=True)
        final_chunks = helpers.balance_multi_surah_chunks(chunks, intent, top_k)
        final_score = top_score
        history_sensitive_followup = bool(riwayat_percakapan) and (
            helpers.should_use_history_for_query(intent.normalized_query)
            or helpers.looks_like_followup_query(intent.normalized_query)
        )
        if self._has_focus_keyword_mismatch(final_chunks, intent) and not history_sensitive_followup:
            # Jika hasil akhir tetap tidak benar-benar match dengan fokus kueri,
            # paksa jalur borderline agar downstream tidak menampilkan kartu
            # referensi yang overconfident.
            final_score = min(final_score, max(0.0, threshold - 0.01))
        return final_chunks, final_score
