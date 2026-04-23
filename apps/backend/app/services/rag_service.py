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
from typing import Optional
from pydantic import BaseModel

from app.config import Settings
from app.models.schemas import ReferensiItem, QueryResponse
from app.services.embedding_service import (
    EmbeddingService,
    RetrievedChunk,
    sanitize_runtime_text,
)
from app.services.query_intent import (
    QueryIntent,
    QueryIntentKind,
    classify_query_intent,
    detect_surah_from_query,
    normalize_query_text,
)
from app.services.llm_service import LLMService

logger = logging.getLogger(__name__)

# ─── Constants & Simple Logic ────────────────────────────────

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

SESSION_BUDGET_EXCEEDED_MESSAGE = (
    "Percakapan pada sesi ini telah mencapai batas kapasitas. "
    "Silakan mulai sesi obrolan baru."
)


class SessionBudgetExceededError(Exception):
    """Error domain untuk sesi yang melampaui budget karakter."""

    def __init__(self, message: str, *, current_chars: int, max_chars: int) -> None:
        super().__init__(message)
        self.current_chars = current_chars
        self.max_chars = max_chars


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
        self._specific_reference_threshold = max(0.68, self._threshold - 0.10)
        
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
        self._max_history_total_chars = settings.rag_max_history_total_chars
        self._history_turn_limit = settings.rag_history_turn_limit
        self._session_char_budget = settings.rag_session_char_budget
        self._answer_cache: dict[str, str] = {}
        self._user_reference_limit = 1

    @staticmethod
    def _get_intent(pertanyaan: str) -> QueryIntent:
        return classify_query_intent(pertanyaan)

    def _query_kind_label(self, query: str) -> str:
        """Label query untuk logging agar observability lebih mudah dibaca."""
        intent = self._get_intent(query)
        if intent.kind == QueryIntentKind.ASK_CONVERSATION_SUMMARY:
            return "query summary percakapan"
        if intent.kind == QueryIntentKind.ASK_SYSTEM_IDENTITY:
            return "query identitas sistem"
        if intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK:
            return "query ayat spesifik"
        if intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH:
            return "query tafsir surah"
        if intent.kind == QueryIntentKind.ASK_KISAH:
            return "query kisah"
        if intent.kind == QueryIntentKind.ASK_SURAH_METADATA:
            return "query metadata surah"
        if intent.kind == QueryIntentKind.ASK_ENTITY_ALIAS:
            return "query alias entitas"
        if intent.kind == QueryIntentKind.ASK_QURAN_METADATA:
            return "query metadata quran"
        return "query tematik"

    @staticmethod
    def _resolve_top_k(intent: QueryIntent, requested_top_k: int) -> int:
        safe_top_k = max(1, min(requested_top_k, 5))
        if intent.kind == QueryIntentKind.ASK_SYSTEM_IDENTITY:
            return 1
        if intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK:
            return 1
        if intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH:
            if len(intent.explicit_surahs) >= 2:
                if intent.full_scope_requested:
                    return max(safe_top_k, 8)
                return max(safe_top_k, 4)
            return max(safe_top_k, 3)
        if intent.kind in {
            QueryIntentKind.ASK_SURAH_METADATA,
            QueryIntentKind.ASK_ENTITY_ALIAS,
            QueryIntentKind.ASK_QURAN_METADATA,
        }:
            return max(safe_top_k, 3)
        return min(safe_top_k, 3)

    @staticmethod
    def _query_requests_verse_reference(normalized_query: str) -> bool:
        return bool(
            re.search(
                r"\b(ayat|rujukan|dalil|surah\s+berapa|surat\s+berapa|teks\s+arab)\b",
                normalized_query,
            )
        )

    @staticmethod
    def _resolve_user_reference_limit(intent: QueryIntent, pertanyaan: str) -> int:
        normalized = normalize_query_text(pertanyaan)

        if intent.kind == QueryIntentKind.ASK_CONVERSATION_SUMMARY:
            return 0
        if intent.kind == QueryIntentKind.ASK_SYSTEM_IDENTITY:
            return 0

        metadata_intents = {
            QueryIntentKind.ASK_SURAH_METADATA,
            QueryIntentKind.ASK_ENTITY_ALIAS,
            QueryIntentKind.ASK_QURAN_METADATA,
        }
        if intent.kind in metadata_intents and not RAGService._query_requests_verse_reference(normalized):
            return 0

        if intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK:
            return 1

        if intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH:
            return 3

        if intent.kind == QueryIntentKind.ASK_KISAH:
            return 3

        # Default tematik umum diprioritaskan ke 3 referensi user-facing
        # selama retrieval memang menemukan kandidat yang relevan.
        return 3

    @staticmethod
    def _is_refusal_answer(answer_text: str) -> bool:
        normalized = normalize_query_text(answer_text)
        refusal_markers = (
            "di luar domain",
            "belum menemukan penjelasan spesifik",
            "belum memiliki data ayat",
            "silakan coba kata kunci lain",
        )
        return any(marker in normalized for marker in refusal_markers)

    @staticmethod
    def _extract_reference_keys_from_text(text: str) -> set[str]:
        if not text:
            return set()

        normalized_text = normalize_query_text(text)
        keys: set[str] = set()

        candidate_patterns = (
            r"\bsurah\s+([a-z][a-z']*(?:[\-\s][a-z][a-z']*){0,4})\s+ayat\s+(\d{1,3})\b",
            r"\bsurah\s+([a-z][a-z']*(?:[\-\s][a-z][a-z']*){0,4})\s+(\d{1,3})\b",
            r"\bsurah\s+([a-z][a-z']*(?:[\-\s][a-z][a-z']*){0,4})\s+\d{1,3}\s*:\s*(\d{1,3})\b",
            r"\b([a-z][a-z']*(?:[\-\s][a-z][a-z']*){0,4})\s+ayat\s+(\d{1,3})\b",
            r"\b([a-z][a-z']*(?:[\-\s][a-z][a-z']*){0,4})\s+\d{1,3}\s*:\s*(\d{1,3})\b",
            r"\b([a-z][a-z']*(?:[\-\s][a-z][a-z']*){0,3})\s*:\s*(\d{1,3})\b",
        )

        for pattern in candidate_patterns:
            for surah_name, ayat in re.findall(pattern, normalized_text):
                canonical_surah = detect_surah_from_query(surah_name)
                if not canonical_surah:
                    continue
                key = f"{RAGService._normalize_reference_surah_key(canonical_surah)}:{ayat}"
                keys.add(key)

        return keys

    @staticmethod
    def _normalize_reference_surah_key(surah_name: str) -> str:
        return normalize_query_text(surah_name).replace("'", "").strip()

    @staticmethod
    def _answer_mentions_reference(answer_text: str, ref: ReferensiItem) -> bool:
        if not answer_text:
            return False

        mentioned = RAGService._extract_reference_keys_from_text(answer_text)
        ref_key = f"{RAGService._normalize_reference_surah_key(ref.surah)}:{ref.ayat}"
        return ref_key in mentioned

    def _extract_allowed_history_reference_keys(self, riwayat_percakapan) -> set[str]:
        if not riwayat_percakapan:
            return set()

        allowed: set[str] = set()
        for item in riwayat_percakapan:
            konten = (getattr(item, "konten", "") or "").strip()
            if not konten:
                continue
            allowed.update(self._extract_reference_keys_from_text(konten))

        return allowed

    @staticmethod
    def _remove_unsupported_reference_mentions(text: str, unsupported: set[str]) -> str:
        if not text or not unsupported:
            return text

        cleaned = text
        for key in unsupported:
            surah_key, ayat = key.split(":", 1)
            surah_pattern = re.escape(surah_key).replace(r"\ ", r"\\s+")

            colon_pattern = re.compile(
                rf"\b{surah_pattern}\s*:\s*{re.escape(ayat)}\b",
                flags=re.IGNORECASE,
            )
            surah_ayat_pattern = re.compile(
                rf"\bsurah\s+{surah_pattern}\s+ayat\s+{re.escape(ayat)}\b",
                flags=re.IGNORECASE,
            )
            parenthetical_pattern = re.compile(
                rf"\b(?:surah\s+)?{surah_pattern}\s*\(\s*\d{{1,3}}\s*:\s*{re.escape(ayat)}\s*\)\b",
                flags=re.IGNORECASE,
            )
            numeric_pattern = re.compile(
                rf"\b(?:surah\s+)?{surah_pattern}\s+\d{{1,3}}\s*:\s*{re.escape(ayat)}\b",
                flags=re.IGNORECASE,
            )
            plain_number_pattern = re.compile(
                rf"\b(?:surah\s+)?{surah_pattern}\s+{re.escape(ayat)}\b",
                flags=re.IGNORECASE,
            )

            cleaned = colon_pattern.sub("", cleaned)
            cleaned = surah_ayat_pattern.sub("", cleaned)
            cleaned = parenthetical_pattern.sub("", cleaned)
            cleaned = numeric_pattern.sub("", cleaned)
            cleaned = plain_number_pattern.sub("", cleaned)

        cleaned = re.sub(r"\s{2,}", " ", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    def _validate_summary_claims_against_history(self, summary_text: str, riwayat_percakapan) -> str:
        if not summary_text:
            return ""

        mentioned = self._extract_reference_keys_from_text(summary_text)
        if not mentioned:
            return summary_text

        allowed = self._extract_allowed_history_reference_keys(riwayat_percakapan)
        unsupported = {key for key in mentioned if key not in allowed}
        if not unsupported:
            return summary_text

        logger.warning(
            "Summary claim validator removed unsupported refs: %s",
            ", ".join(sorted(unsupported)),
        )
        return self._remove_unsupported_reference_mentions(summary_text, unsupported)

    @staticmethod
    def _strip_reference_mentions_for_summary(text: str) -> str:
        if not text:
            return ""

        cleaned = text
        cleaned = re.sub(
            r"(?is)\*\*?\s*rujukan\s+ayat\s*:.*$",
            "",
            cleaned,
        )
        cleaned = re.sub(
            r"\b(?:dalam|pada|tentang|mengenai)\s+(?:surah\s+)?"
            r"[A-Za-z][A-Za-z'\-]*(?:[\s\-][A-Za-z][A-Za-z'\-]*){0,3}\s*:\s*\d{1,3}\b",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(
            r"\b(?:surah\s+)?[A-Za-z][A-Za-z'\-]*(?:[\s\-][A-Za-z][A-Za-z'\-]*){0,3}\s*:\s*\d{1,3}\b",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(
            r"\b(?:dalam|pada|tentang|mengenai)\s+(?:surah\s+)?"
            r"[A-Za-z][A-Za-z'\-]*(?:[\s\-][A-Za-z][A-Za-z'\-]*){0,3}\s*\(\s*\d{1,3}\s*:\s*\d{1,3}\s*\)",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        mentioned_refs = RAGService._extract_reference_keys_from_text(cleaned)
        cleaned = RAGService._remove_unsupported_reference_mentions(cleaned, mentioned_refs)
        cleaned = re.sub(
            r"\b(dalam|pada|tentang|mengenai)\s*(?=[.,;:!?]|$)",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"\(\s*\)", "", cleaned)
        cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
        cleaned = re.sub(r"\s{2,}", " ", cleaned)
        cleaned = re.sub(r"\n{2,}", "\n", cleaned)
        return cleaned.strip(" \n-:")

    def _build_history_only_summary(self, riwayat_percakapan) -> str:
        if not riwayat_percakapan:
            return "Belum ada riwayat percakapan yang bisa diringkas."

        recent_items = list(riwayat_percakapan)[-self._history_turn_limit :]
        user_messages: list[str] = []
        ai_messages: list[str] = []

        for item in recent_items:
            konten = self._strip_reference_mentions_for_summary(
                (getattr(item, "konten", "") or "").strip()
            )
            if not konten:
                continue
            peran = (getattr(item, "peran", "") or "").lower().strip()
            if peran == "user":
                user_messages.append(self._clip_text(konten, 140))
            elif peran == "ai":
                ai_messages.append(self._clip_text(konten, 180))

        highlights = user_messages[-3:]
        answers = ai_messages[-2:]

        lines: list[str] = ["Ringkasan percakapan saat ini:"]
        if highlights:
            lines.append("- Topik yang ditanyakan pengguna: " + " | ".join(highlights))
        if answers:
            lines.append("- Inti jawaban yang sudah diberikan: " + " | ".join(answers))

        lines.append("Silakan pilih satu poin jika Anda ingin saya lanjutkan pembahasan lebih mendalam.")
        summary = "\n".join(lines)
        return self._validate_summary_claims_against_history(summary, riwayat_percakapan)

    def _iter_summary_tokens(self, summary_text: str):
        # Tokenisasi ringan agar tetap kompatibel dengan alur SSE token-by-token.
        for chunk in re.findall(r"\S+\s*", summary_text):
            yield chunk

    @staticmethod
    def _build_system_identity_answer() -> str:
        return (
            "Qur'an RAG adalah asisten tanya jawab khusus domain Al-Qur'an yang "
            "menggunakan pendekatan Retrieval-Augmented Generation (RAG).\n\n"
            "Yang bisa saya bantu:\n"
            "- Menjelaskan ayat, tema, tafsir ringkas, dan keterkaitan antar ayat berdasarkan data yang tersedia.\n"
            "- Menjawab pertanyaan metadata Al-Qur'an yang memang ada dalam konteks sistem.\n"
            "- Melanjutkan diskusi secara kontekstual dalam sesi obrolan yang sama.\n\n"
            "Cakupan dan batasan:\n"
            "- Jawaban dibatasi pada data yang tersedia di basis data sistem (vektor + metadata).\n"
            "- Saya tidak menebak dan tidak menambahkan rujukan baru jika tidak didukung konteks.\n"
            "- Jika data tidak tersedia atau tidak relevan, saya akan menyampaikan keterbatasan secara jujur."
        )

    @classmethod
    def _build_surah_alias_metadata_answer(
        cls,
        intent: QueryIntent,
        pertanyaan: str,
    ) -> str:
        """Jawaban deterministik untuk query alias surah.

        Sistem saat ini belum mengindeks field alias/nama lain surah secara
        terstruktur. Karena itu, query alias tidak boleh diserahkan ke LLM
        berbasis ayat agar tidak memicu hallucination dari pengetahuan internal.
        """
        surah_label = sanitize_runtime_text(intent.explicit_surah or "surah tersebut")
        normalized_query = normalize_query_text(pertanyaan)
        asks_explicit_reference = cls._query_requests_verse_reference(normalized_query) or (
            "eksplisit" in normalized_query
        )

        if asks_explicit_reference:
            return (
                f"Dalam data sistem yang tersedia saat ini, saya belum menemukan metadata alias "
                f"resmi untuk Surah {surah_label} dan belum menemukan ayat yang secara eksplisit "
                "menyebut nama lain surah tersebut. Karena itu, saya tidak akan menebak atau "
                "memaksakan rujukan yang tidak didukung data sistem."
            )

        return (
            f"Dalam data sistem yang tersedia saat ini, saya belum menemukan metadata alias resmi "
            f"untuk Surah {surah_label}. Karena itu, saya tidak akan menebak nama lainnya."
        )

    def _select_user_references(
        self,
        intent: QueryIntent,
        pertanyaan: str,
        referensi: list[ReferensiItem],
    ) -> list[ReferensiItem]:
        if not referensi:
            return []

        ref_limit = self._resolve_user_reference_limit(intent, pertanyaan)
        if ref_limit <= 0:
            return []

        # User-facing references dibatasi adaptif supaya UI tetap fokus,
        # sementara retrieval internal tetap overfetch untuk grounding.
        return referensi[:ref_limit]

    @staticmethod
    def _normalize_question(question: str) -> str:
        return normalize_query_text(question)

    @staticmethod
    def _build_reference_signature(referensi: list[ReferensiItem]) -> str:
        return "|".join(f"{r.surah}:{r.ayat}" for r in referensi)

    @staticmethod
    def _looks_like_followup_query(normalized_query: str) -> bool:
        tokens = [token for token in normalized_query.split() if token]
        if not tokens:
            return False

        short_followup_markers = (
            "lanjut",
            "maksud",
            "jelas",
            "rinc",
            "urai",
            "tersebut",
            "ayatnya",
            "surahnya",
            "topiknya",
            "bahasannya",
            "konteksnya",
        )
        if len(tokens) <= 3 and any(marker in normalized_query for marker in short_followup_markers):
            return True

        return bool(
            re.search(
                r"\b("
                r"lanjut(?:kan)?|"
                r"jelaskan(?:\s+lagi|\s+lanjut)?|"
                r"maksudnya|"
                r"yang\s+dimaksud|"
                r"ayat(?:nya|\s+tersebut)|"
                r"surah(?:nya|\s+tersebut)|"
                r"tema(?:nya|\s+ini)|"
                r"topik(?:nya|\s+ini)|"
                r"bahasan(?:nya|\s+ini)|"
                r"pembahasan(?:nya|\s+ini)|"
                r"penjelasan\s+lanjut|"
                r"uraikan\s+lebih\s+lanjut"
                r")\b",
                normalized_query,
            )
        )

    @staticmethod
    def _estimate_session_char_usage(pertanyaan: str, riwayat_percakapan) -> int:
        total_chars = len((pertanyaan or "").strip())
        if not riwayat_percakapan:
            return total_chars

        for item in riwayat_percakapan:
            konten = (getattr(item, "konten", "") or "").strip()
            if not konten:
                continue
            total_chars += len(konten)
        return total_chars

    def ensure_session_budget(
        self,
        pertanyaan: str,
        riwayat_percakapan=None,
        session_total_chars: int | None = None,
    ) -> None:
        if session_total_chars is not None and session_total_chars > 0:
            total_chars = session_total_chars
        else:
            total_chars = self._estimate_session_char_usage(pertanyaan, riwayat_percakapan)
        if total_chars <= self._session_char_budget:
            return

        logger.info(
            "Session budget exceeded: total=%d budget=%d",
            total_chars,
            self._session_char_budget,
        )
        raise SessionBudgetExceededError(
            SESSION_BUDGET_EXCEEDED_MESSAGE,
            current_chars=total_chars,
            max_chars=self._session_char_budget,
        )

    @staticmethod
    def _extract_last_reference(riwayat_percakapan) -> str:
        if not riwayat_percakapan:
            return ""

        recent_items = list(riwayat_percakapan)[-4:]
        pattern = re.compile(r"\b([A-Za-z][A-Za-z'\-\s]+):\s*(\d{1,3})\b")

        for item in reversed(recent_items):
            konten = (getattr(item, "konten", "") or "").strip()
            if not konten:
                continue
            matches = pattern.findall(konten)
            if matches:
                surah, ayat = matches[-1]
                return f"{surah.strip()}:{ayat}"

        return ""

    @staticmethod
    def _build_history_anchor(riwayat_percakapan) -> str:
        if not riwayat_percakapan:
            return ""

        recent_items = list(riwayat_percakapan)[-4:]
        last_user = ""
        last_ai = ""

        for item in reversed(recent_items):
            konten = (getattr(item, "konten", "") or "").strip()
            if not konten:
                continue
            peran = (getattr(item, "peran", "") or "").lower().strip()
            if not last_ai and peran == "ai":
                last_ai = konten
            if not last_user and peran == "user":
                last_user = konten
            if last_user and last_ai:
                break

        pieces: list[str] = []
        if last_user:
            pieces.append(
                f"pertanyaan sebelumnya: {RAGService._clip_text(last_user, 180)}"
            )
        if last_ai:
            pieces.append(
                f"jawaban sebelumnya: {RAGService._clip_text(last_ai, 180)}"
            )

        last_reference = RAGService._extract_last_reference(riwayat_percakapan)
        if last_reference:
            pieces.append(f"rujukan terakhir: {last_reference}")

        return " | ".join(pieces)

    def _build_recent_history_window(self, riwayat_percakapan) -> str:
        if not riwayat_percakapan:
            return ""

        recent_items = list(riwayat_percakapan)[-4:]
        parts: list[str] = []
        for item in recent_items:
            peran = "Pengguna" if (getattr(item, "peran", "") or "").lower().strip() == "user" else "Asisten"
            konten = self._clip_text(
                (getattr(item, "konten", "") or "").strip(),
                220,
            )
            if konten:
                parts.append(f"{peran}: {konten}")
        return "\n".join(parts)

    def _prioritize_history_references_for_followup(
        self,
        chunks: list[RetrievedChunk],
        intent: QueryIntent,
        riwayat_percakapan,
    ) -> list[RetrievedChunk]:
        if not chunks or not riwayat_percakapan:
            return chunks

        if intent.explicit_surah or intent.explicit_ayat is not None:
            return chunks

        if not self._looks_like_followup_query(intent.normalized_query):
            return chunks

        allowed_keys = self._extract_allowed_history_reference_keys(riwayat_percakapan)
        if not allowed_keys:
            return chunks

        prioritized = [
            chunk for chunk in chunks
            if f"{self._normalize_reference_surah_key(chunk.nama_surah)}:{chunk.ayat}" in allowed_keys
        ]
        return prioritized or chunks

    async def _build_history_aware_retrieval_query(
        self,
        intent: QueryIntent,
        riwayat_percakapan,
    ) -> str:
        base_query = intent.retrieval_query.strip()
        if not riwayat_percakapan:
            return base_query

        if intent.explicit_surah or intent.explicit_ayat is not None:
            return base_query

        if not self._looks_like_followup_query(intent.normalized_query):
            return base_query

        anchor = self._build_history_anchor(riwayat_percakapan)
        if not anchor:
            return base_query
        history_window = self._build_recent_history_window(riwayat_percakapan)
        rewritten = await self._llm.rewrite_followup_query(
            query=base_query,
            conversation_history=history_window,
        )
        rewritten = rewritten.strip()
        if rewritten and rewritten != base_query:
            return rewritten

        return f"{base_query} konteks percakapan sebelumnya: {anchor}".strip()

    async def _refine_retrieval_query_if_needed(
        self,
        pertanyaan: str,
        intent: QueryIntent,
        top_score: float,
        threshold: float,
    ) -> str:
        if top_score >= threshold:
            return intent.retrieval_query

        if intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK:
            return intent.retrieval_query

        context_hint = (
            f"kind={intent.kind.value}; "
            f"fields={','.join(intent.requested_metadata_fields) or '-'}; "
            f"surah={','.join(intent.explicit_surahs) or intent.explicit_surah or '-'}"
        )
        refined = await self._llm.refine_search_query(
            pertanyaan,
            context_hint=context_hint,
        )
        return refined or intent.retrieval_query

    def _build_answer_cache_key(
        self,
        pertanyaan: str,
        referensi: list[ReferensiItem],
        riwayat: str,
    ) -> str:
        intent = self._get_intent(pertanyaan)
        normalized_question = intent.normalized_query
        ref_signature = self._build_reference_signature(referensi)
        history_signature = normalize_query_text(riwayat)
        return f"{normalized_question}||{ref_signature}||{history_signature}"

    def _get_threshold(self, pertanyaan: str) -> float:
        """Threshold adaptif berdasarkan jenis query."""
        intent = self._get_intent(pertanyaan)
        if intent.kind == QueryIntentKind.ASK_SYSTEM_IDENTITY:
            return 0.0
        if intent.kind in {QueryIntentKind.ASK_TAFSIR_SURAH, QueryIntentKind.ASK_AYAT_SPESIFIK}:
            return self._specific_reference_threshold
        if intent.kind in {QueryIntentKind.ASK_SURAH_METADATA, QueryIntentKind.ASK_ENTITY_ALIAS}:
            return max(self._threshold + 0.06, 0.76)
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

    @staticmethod
    def _clip_text_by_sentence(text: str, max_chars: int) -> str:
        if not text:
            return ""
        text = text.strip()
        if len(text) <= max_chars:
            return text

        sentences = re.split(r"(?<=[.!?])\s+", text)
        clipped: list[str] = []
        current_length = 0
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            projected = current_length + len(sentence) + (1 if clipped else 0)
            if projected > max_chars:
                break
            clipped.append(sentence)
            current_length = projected

        if clipped:
            joined = " ".join(clipped).strip()
            if joined and len(joined) <= max_chars:
                return joined

        return text[:max_chars].rstrip() + "..."

    @staticmethod
    def _filter_chunks_by_intent(
        chunks: list[RetrievedChunk],
        intent: QueryIntent,
    ) -> list[RetrievedChunk]:
        """Filter hasil retrieval agar selaras intent eksplisit user."""
        filtered = chunks

        if intent.explicit_surah:
            allowed_surahs = set(intent.explicit_surahs or [intent.explicit_surah])
            filtered = [c for c in filtered if c.nama_surah in allowed_surahs]

        if intent.explicit_ayat is not None:
            filtered = [c for c in filtered if c.ayat == intent.explicit_ayat]

        return filtered

    @staticmethod
    def _balance_multi_surah_chunks(
        chunks: list[RetrievedChunk],
        intent: QueryIntent,
        top_k: int,
    ) -> list[RetrievedChunk]:
        if len(intent.explicit_surahs) < 2:
            return chunks[:top_k]

        grouped: dict[str, list[RetrievedChunk]] = {name: [] for name in intent.explicit_surahs}

        for chunk in chunks:
            if chunk.nama_surah in grouped:
                grouped[chunk.nama_surah].append(chunk)

        for bucket in grouped.values():
            bucket.sort(key=lambda item: item.score, reverse=True)

        selected: list[RetrievedChunk] = []
        used_keys: set[str] = set()

        # Round-robin pass: pastikan setiap surah muncul dulu sebelum diisi sisanya.
        max_rounds = max(len(bucket) for bucket in grouped.values()) if grouped else 0
        for round_idx in range(max_rounds):
            if len(selected) >= top_k:
                break
            for surah_name in intent.explicit_surahs:
                if len(selected) >= top_k:
                    break
                bucket = grouped.get(surah_name, [])
                if round_idx >= len(bucket):
                    continue
                candidate = bucket[round_idx]
                key = f"{candidate.nama_surah}:{candidate.ayat}"
                if key in used_keys:
                    continue
                selected.append(candidate)
                used_keys.add(key)

        if len(selected) < top_k:
            remaining = [chunk for chunk in chunks if f"{chunk.nama_surah}:{chunk.ayat}" not in used_keys]
            remaining.sort(key=lambda item: item.score, reverse=True)
            for candidate in remaining:
                if len(selected) >= top_k:
                    break
                key = f"{candidate.nama_surah}:{candidate.ayat}"
                if key in used_keys:
                    continue
                selected.append(candidate)
                used_keys.add(key)

        return selected[:top_k]

    @staticmethod
    def _align_answer_citations(
        jawaban: str,
        referensi: list[ReferensiItem],
        intent: QueryIntent,
    ) -> str:
        """Pastikan footer sitasi hanya berisi referensi yang benar-benar dipakai."""
        if not referensi:
            return jawaban

        allowed = []
        for ref in referensi:
            if RAGService._answer_mentions_reference(jawaban, ref):
                allowed.append(f"{ref.surah}:{ref.ayat}")

        if intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK and allowed:
            allowed = allowed[:1]
        elif not allowed:
            # Untuk jawaban tematik/tafsir, footer sitasi cukup memuat rujukan
            # utama yang benar-benar dibahas agar tidak membingungkan user.
            allowed = [f"{referensi[0].surah}:{referensi[0].ayat}"]

        footer = "\n\n**Rujukan ayat:**\n" + "\n".join(f"- {ref}" for ref in allowed)

        if "rujukan ayat" not in jawaban.lower():
            return jawaban.rstrip() + footer

        # Ganti hanya marker section sitasi yang eksplisit (baris sendiri),
        # bukan frasa naratif seperti "berdasarkan rujukan ayat ...".
        section_marker = re.search(
            r"(?:^|\n)\s*(?:\*\*\s*)?rujukan\s+ayat\s*:\s*(?:\*\*)?\s*(?:\n|$)",
            jawaban,
            flags=re.IGNORECASE,
        )
        if section_marker:
            answer_head = jawaban[: section_marker.start()].rstrip()
            return answer_head + footer

        return jawaban.rstrip() + footer

    @staticmethod
    def _select_answer_aligned_references(
        jawaban: str,
        referensi: list[ReferensiItem],
        intent: QueryIntent,
    ) -> list[ReferensiItem]:
        if not referensi:
            return []

        matched = [
            ref for ref in referensi
            if RAGService._answer_mentions_reference(jawaban, ref)
        ]

        if intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK:
            return (matched or referensi)[:1]

        if matched:
            return matched

        return referensi[:1]

    @staticmethod
    def _sanitize_llm_output(text: str) -> str:
        if not text:
            return ""

        sanitized = text

        # Hapus blok reasoning mentah yang kadang dikirim model fallback.
        sanitized = re.sub(
            r"<think\b[^>]*>.*?</think>",
            "",
            sanitized,
            flags=re.IGNORECASE | re.DOTALL,
        )
        sanitized = re.sub(
            r"<think\b[^>]*>.*$",
            "",
            sanitized,
            flags=re.IGNORECASE | re.DOTALL,
        )
        sanitized = re.sub(r"</?think\b[^>]*>", "", sanitized, flags=re.IGNORECASE)
        sanitized = re.sub(
            r"</?(?:conversation_history|user_context|system|role|instructions|"
            r"refusal_message|final_reminder|session_state|output_format)\b[^>]*>",
            "",
            sanitized,
            flags=re.IGNORECASE,
        )
        sanitized = re.sub(
            r"(?i)(?:^|[\s.])informasi\s+ini\s+ditemukan\s+dalam\s+"
            r"(?:conversation_history|user_context)\b\.?",
            ".",
            sanitized,
        )
        sanitized = re.sub(
            r"(?i)(?:^|[\s.])berdasarkan\s+"
            r"(?:conversation_history|user_context|prompt|instruksi\s+sistem)\b\.?",
            ".",
            sanitized,
        )
        sanitized = re.sub(
            r"(?i)\b(?:conversation_history|user_context|refusal_message|"
            r"final_reminder|session_state|output_format)\b",
            "",
            sanitized,
        )

        sanitized = re.sub(r"\n{3,}", "\n\n", sanitized)
        return sanitized.strip()

    @staticmethod
    def _postprocess_answer_by_mode(jawaban: str, answer_mode: str) -> str:
        if not jawaban:
            return ""

        cleaned = jawaban.replace("\r\n", "\n")
        cleaned = "\n".join(line.rstrip() for line in cleaned.split("\n"))
        cleaned = re.sub(r"(?m)^\s*[•●◦▪]\s*", "- ", cleaned)
        cleaned = re.sub(r"(?m)^\s*\*\s+", "- ", cleaned)
        cleaned = re.sub(r"(?m)^\s*(\d+)\)\s+", r"\1. ", cleaned)
        cleaned = re.sub(
            r"(?im)^\s*pesan\s+moral\s*[:\-]?\s*",
            "Pesan Moral: ",
            cleaned,
        )

        if answer_mode in {"metadata", "identity"}:
            cleaned = re.sub(
                r"\n?\s*pesan\s+moral\s*:\s*.*?(?=\n\n|\Z)",
                "",
                cleaned,
                flags=re.IGNORECASE | re.DOTALL,
            )
            cleaned = re.sub(
                r"\n?\s*apakah\s+anda\s+ingin\s+saya\s+lanjutkan.*?(?=\n\n|\Z)",
                "",
                cleaned,
                flags=re.IGNORECASE | re.DOTALL,
            )
            cleaned = re.sub(
                r"(?i)\.?\s*informasi\s+ini\s+ditemukan\s+dalam\s+.*?(?=\n|$)",
                "",
                cleaned,
            )
            cleaned = re.sub(r"\n{2,}", "\n", cleaned)

        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    @staticmethod
    def _build_follow_up(
        intent: QueryIntent,
        referensi: list[ReferensiItem] | None = None,
        riwayat_percakapan=None,
    ) -> str:
        refs = referensi or []
        if not refs:
            return ""

        if intent.kind in {
            QueryIntentKind.ASK_SYSTEM_IDENTITY,
            QueryIntentKind.ASK_SURAH_METADATA,
            QueryIntentKind.ASK_ENTITY_ALIAS,
            QueryIntentKind.ASK_QURAN_METADATA,
        }:
            return ""

        lead = refs[0]
        ref_label = f"{lead.surah}:{lead.ayat}"

        if intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK:
            return f"Apakah Anda ingin saya lanjutkan dengan tafsir ringkas dari {ref_label}?"

        if intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH and len(refs) > 1:
            return "Apakah Anda ingin saya lanjutkan dengan perbandingan poin utama antar ayat rujukan ini?"

        return f"Apakah Anda ingin saya lanjutkan dengan ayat terkait lain yang masih satu tema dengan {ref_label}?"

    @staticmethod
    def _detect_answer_mode(intent: QueryIntent, pertanyaan: str) -> str:
        normalized = normalize_query_text(pertanyaan)
        if intent.kind == QueryIntentKind.ASK_CONVERSATION_SUMMARY:
            return "conversation_summary"
        if intent.kind == QueryIntentKind.ASK_SYSTEM_IDENTITY:
            return "identity"
        if intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH and len(intent.explicit_surahs) >= 2:
            return "multi_surah"
        if intent.kind in {QueryIntentKind.ASK_SURAH_METADATA, QueryIntentKind.ASK_ENTITY_ALIAS}:
            return "metadata"
        if intent.kind == QueryIntentKind.ASK_QURAN_METADATA:
            return "metadata"
        if "tafsir" in normalized or intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH:
            return "tafsir"
        if intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK:
            return "ayat"
        return "tematik"

    async def _retrieve_chunks(self, pertanyaan: str, top_k: int, riwayat_percakapan=None):
        """Retrieve, deduplicate, sort. Returns (chunks, skor_tertinggi, intent)."""
        intent = self._get_intent(pertanyaan)

        # Overfetching: Mengambil lebih banyak chunk untuk memastikan kita mendapatkan 
        # ayat unik yang relevan setelah deduplikasi (terutama jika ada chunking tahlili).
        overfetch_k = max(top_k * 3, 15)

        retrieval_query = await self._build_history_aware_retrieval_query(
            intent,
            riwayat_percakapan,
        )

        if len(intent.explicit_surahs) > 1 and intent.explicit_ayat is None:
            raw = []
            per_surah_k = max(6, overfetch_k // len(intent.explicit_surahs))
            for surah_name in intent.explicit_surahs:
                scoped_query = f"{retrieval_query} surah {surah_name}".strip()
                scoped = await self._embedding.retrieve(
                    query=scoped_query,
                    top_k=per_surah_k,
                    surah_name=surah_name,
                    ayat_number=None,
                    auto_detect_surah=False,
                )
                raw.extend(scoped)
        else:
            raw = await self._embedding.retrieve(
                query=retrieval_query,
                top_k=overfetch_k,
                surah_name=intent.explicit_surah,
                ayat_number=intent.explicit_ayat,
                auto_detect_surah=False,
            )

        if not raw:
            refined_query = await self._refine_retrieval_query_if_needed(
                pertanyaan,
                intent,
                0.0,
                self._get_threshold(pertanyaan),
            )
            if refined_query and refined_query != retrieval_query:
                raw = await self._embedding.retrieve(
                    query=refined_query,
                    top_k=overfetch_k,
                    surah_name=intent.explicit_surah,
                    ayat_number=intent.explicit_ayat,
                    auto_detect_surah=False,
                )

        if not raw:
            return [], 0.0, intent

        if intent.explicit_surah or intent.explicit_ayat:
            logger.info(
                "Intent detected: surah=%s ayat=%s query='%s'",
                intent.explicit_surah or "-",
                intent.explicit_ayat or "-",
                pertanyaan[:80],
            )

        # Skor cosine similarity dipakai untuk score gate.
        top_score = max(chunk.score for chunk in raw)

        refined_query = await self._refine_retrieval_query_if_needed(
            pertanyaan,
            intent,
            top_score,
            self._get_threshold(pertanyaan),
        )
        if refined_query and refined_query != retrieval_query:
            refined_raw = await self._embedding.retrieve(
                query=refined_query,
                top_k=overfetch_k,
                surah_name=intent.explicit_surah,
                ayat_number=intent.explicit_ayat,
                auto_detect_surah=False,
            )
            raw.extend(refined_raw)

            unique_after_refine: dict[str, RetrievedChunk] = {}
            for chunk in raw:
                key = f"{chunk.nama_surah}:{chunk.ayat}"
                if key not in unique_after_refine or chunk.score > unique_after_refine[key].score:
                    unique_after_refine[key] = chunk
            raw = list(unique_after_refine.values())
            top_score = max(chunk.score for chunk in raw)
        
        # Deduplikasi berdasarkan Surah-Ayat
        chunks = self._deduplicate_chunks(raw)
        scoped_chunks = self._filter_chunks_by_intent(chunks, intent)
        if scoped_chunks:
            chunks = scoped_chunks
        chunks = self._prioritize_history_references_for_followup(
            chunks,
            intent,
            riwayat_percakapan,
        )

        # Urutkan kandidat berdasar skor kemiripan tertinggi.
        chunks.sort(key=lambda c: c.score, reverse=True)
        chunks = self._balance_multi_surah_chunks(chunks, intent, top_k)
        return chunks, top_score, intent

    @staticmethod
    def _build_referensi(chunks: list[RetrievedChunk]) -> list[ReferensiItem]:
        return [
            ReferensiItem(
                skor_kemiripan=round(c.score, 4),
                surah=c.nama_surah, ayat=c.ayat,
                teks_arab=c.teks_arab, terjemahan=c.terjemahan,
                transliterasi=c.transliterasi,
                tafsir_wajiz=c.tafsir_wajiz,
                tafsir_tahlili=c.tafsir_tahlili,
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
                    f"Tafsir Tahlili (dipadatkan): {self._clip_text(chunk.tafsir_tahlili, self._max_tafsir_tahlili_compact_chars)}"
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

        recent_items = list(riwayat_percakapan)[-self._history_turn_limit :]
        parts: list[str] = []
        consumed_chars = 0

        for item in recent_items:
            peran = "Pengguna" if item.peran == "user" else "Asisten"
            clipped_content = self._clip_text_by_sentence(
                item.konten,
                self._max_history_item_chars,
            )
            line = f"{peran}: {clipped_content}"
            projected = consumed_chars + len(line) + 1

            if projected > self._max_history_total_chars:
                remaining = self._max_history_total_chars - consumed_chars
                if remaining <= 12:
                    break
                prefix = f"{peran}: "
                budget_for_content = max(0, remaining - len(prefix))
                clipped_tail = self._clip_text_by_sentence(
                    item.konten,
                    budget_for_content,
                )
                clipped_line = (prefix + clipped_tail).strip()
                parts.append(clipped_line)
                consumed_chars += len(clipped_line) + 1
                break

            parts.append(line)
            consumed_chars = projected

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
        pre_intent = self._get_intent(pertanyaan)

        if pre_intent.kind == QueryIntentKind.ASK_SYSTEM_IDENTITY:
            identity_answer = self._postprocess_answer_by_mode(
                self._build_system_identity_answer(),
                "identity",
            )
            return QueryResponse(
                status="success",
                pertanyaan=pertanyaan,
                jawaban_llm=identity_answer,
                referensi=[],
                follow_up="",
                skor_tertinggi=0.0,
            )

        if pre_intent.kind == QueryIntentKind.ASK_CONVERSATION_SUMMARY:
            summary = self._build_history_only_summary(riwayat_percakapan)
            return QueryResponse(
                status="success",
                pertanyaan=pertanyaan,
                jawaban_llm=summary,
                referensi=[],
                follow_up="",
                skor_tertinggi=0.0,
            )

        if pre_intent.kind == QueryIntentKind.ASK_SURAH_METADATA:
            metadata_answer = self._postprocess_answer_by_mode(
                self._build_surah_alias_metadata_answer(pre_intent, pertanyaan),
                "metadata",
            )
            return QueryResponse(
                status="success",
                pertanyaan=pertanyaan,
                jawaban_llm=metadata_answer,
                referensi=[],
                follow_up="",
                skor_tertinggi=0.0,
            )

        effective_top_k = self._resolve_top_k(pre_intent, top_k)
        chunks, skor, intent = await self._retrieve_chunks(
            pertanyaan,
            effective_top_k,
            riwayat_percakapan,
        )

        if not chunks:
            logger.info("0 chunk untuk: '%s'", pertanyaan)
            return QueryResponse(
                status="success", pertanyaan=pertanyaan,
                jawaban_llm=NO_DATA_MESSAGE, referensi=[],
                follow_up=self._build_follow_up(intent, [], riwayat_percakapan),
                skor_tertinggi=0.0,
            )

        referensi_all = self._build_referensi(chunks)[:effective_top_k]
        referensi = self._select_user_references(intent, pertanyaan, referensi_all)
        threshold = self._get_threshold(pertanyaan)
        query_kind = self._query_kind_label(pertanyaan)
        answer_mode = self._detect_answer_mode(intent, pertanyaan)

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
                referensi=[], follow_up=self._build_follow_up(intent, [], riwayat_percakapan), skor_tertinggi=round(skor, 4),
            )

        konteks = self._build_context(chunks)
        riwayat = self._build_riwayat(riwayat_percakapan)
        cache_key = self._build_answer_cache_key(pertanyaan, referensi_all, riwayat)

        cached_answer = self._answer_cache.get(cache_key)
        if cached_answer:
            logger.info("RAG cache hit: q='%s'", pertanyaan[:50])
            return QueryResponse(
                status="success", pertanyaan=pertanyaan,
                jawaban_llm=cached_answer, referensi=referensi,
                follow_up=self._build_follow_up(intent, referensi, riwayat_percakapan),
                skor_tertinggi=round(skor, 4),
            )

        jawaban = await self._llm.generate(
            konteks=konteks,
            pertanyaan=pertanyaan,
            riwayat=riwayat,
            is_first_turn=not bool(riwayat_percakapan),
            answer_mode=answer_mode,
        )
        jawaban = self._sanitize_llm_output(jawaban)
        jawaban = self._postprocess_answer_by_mode(jawaban, answer_mode)
        if not jawaban:
            jawaban = NO_DATA_MESSAGE

        if self._is_refusal_answer(jawaban):
            referensi = []

        referensi = self._select_answer_aligned_references(jawaban, referensi, intent)
        jawaban = self._align_answer_citations(jawaban, referensi, intent)
        self._answer_cache[cache_key] = jawaban

        logger.info(
            "RAG done: q='%s' skor=%.4f refs=%d threshold=%.2f (%s)",
            pertanyaan[:50], skor, len(referensi), threshold, query_kind,
        )
        return QueryResponse(
            status="success", pertanyaan=pertanyaan,
            jawaban_llm=jawaban, referensi=referensi,
            follow_up=self._build_follow_up(intent, referensi, riwayat_percakapan),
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
        pre_intent = self._get_intent(pertanyaan)

        if pre_intent.kind == QueryIntentKind.ASK_SYSTEM_IDENTITY:
            identity_answer = self._postprocess_answer_by_mode(
                self._build_system_identity_answer(),
                "identity",
            )
            yield {
                "type": "referensi",
                "referensi": [],
                "skor_tertinggi": 0.0,
                "pertanyaan": pertanyaan,
            }
            for token in self._iter_summary_tokens(identity_answer):
                yield {"type": "token", "content": token}
            yield {
                "type": "complete",
                "response": QueryResponse(
                    status="success",
                    pertanyaan=pertanyaan,
                    jawaban_llm=identity_answer,
                    referensi=[],
                    follow_up="",
                    skor_tertinggi=0.0,
                ).model_dump(),
            }
            return

        if pre_intent.kind == QueryIntentKind.ASK_CONVERSATION_SUMMARY:
            summary = self._build_history_only_summary(riwayat_percakapan)
            yield {
                "type": "referensi",
                "referensi": [],
                "skor_tertinggi": 0.0,
                "pertanyaan": pertanyaan,
            }
            for token in self._iter_summary_tokens(summary):
                yield {"type": "token", "content": token}
            yield {
                "type": "complete",
                "response": QueryResponse(
                    status="success",
                    pertanyaan=pertanyaan,
                    jawaban_llm=summary,
                    referensi=[],
                    follow_up="",
                    skor_tertinggi=0.0,
                ).model_dump(),
            }
            return

        if pre_intent.kind == QueryIntentKind.ASK_SURAH_METADATA:
            metadata_answer = self._postprocess_answer_by_mode(
                self._build_surah_alias_metadata_answer(pre_intent, pertanyaan),
                "metadata",
            )
            yield {
                "type": "referensi",
                "referensi": [],
                "skor_tertinggi": 0.0,
                "pertanyaan": pertanyaan,
            }
            for token in self._iter_summary_tokens(metadata_answer):
                yield {"type": "token", "content": token}
            yield {
                "type": "complete",
                "response": QueryResponse(
                    status="success",
                    pertanyaan=pertanyaan,
                    jawaban_llm=metadata_answer,
                    referensi=[],
                    follow_up="",
                    skor_tertinggi=0.0,
                ).model_dump(),
            }
            return

        effective_top_k = self._resolve_top_k(pre_intent, top_k)
        chunks, skor, intent = await self._retrieve_chunks(
            pertanyaan,
            effective_top_k,
            riwayat_percakapan,
        )

        if not chunks:
            yield {
                "type": "complete",
                "response": QueryResponse(
                    status="success", pertanyaan=pertanyaan,
                    jawaban_llm=NO_DATA_MESSAGE, referensi=[],
                    follow_up=self._build_follow_up(intent, [], riwayat_percakapan),
                    skor_tertinggi=0.0,
                ).model_dump(),
            }
            return

        referensi_all = self._build_referensi(chunks)[:effective_top_k]
        referensi = self._select_user_references(intent, pertanyaan, referensi_all)
        threshold = self._get_threshold(pertanyaan)
        query_kind = self._query_kind_label(pertanyaan)
        answer_mode = self._detect_answer_mode(intent, pertanyaan)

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
                    referensi=[], follow_up=self._build_follow_up(intent, [], riwayat_percakapan), skor_tertinggi=round(skor, 4),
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
        answer_buffer = []
        async for token in self._llm.stream(
            konteks=konteks,
            pertanyaan=pertanyaan,
            riwayat=riwayat,
            is_first_turn=not bool(riwayat_percakapan),
            answer_mode=answer_mode,
        ):
            answer_buffer.append(token)
            yield {"type": "token", "content": token}

        final_answer = "".join(answer_buffer)
        final_answer = self._sanitize_llm_output(final_answer)
        final_answer = self._postprocess_answer_by_mode(final_answer, answer_mode)
        if not final_answer:
            final_answer = NO_DATA_MESSAGE

        if self._is_refusal_answer(final_answer):
            referensi = []

        referensi = self._select_answer_aligned_references(final_answer, referensi, intent)
        final_answer = self._align_answer_citations(final_answer, referensi, intent)
        yield {
            "type": "complete",
            "response": QueryResponse(
                status="success",
                pertanyaan=pertanyaan,
                jawaban_llm=final_answer,
                referensi=referensi,
                    follow_up=self._build_follow_up(intent, referensi, riwayat_percakapan),
                skor_tertinggi=round(skor, 4),
            ).model_dump(),
        }


# TODO(maintainability): simpan histogram skor retrieval per kategori query
# untuk memudahkan kalibrasi threshold tanpa eksperimen manual berulang.
