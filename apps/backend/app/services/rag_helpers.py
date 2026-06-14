"""
Why: File ini berfungsi sebagai layer fasad orchestrator tingkat tinggi (High-Level Service Orchestrator) untuk standarisasi label kueri dan deteksi pola penolakan.
Kegunaan & Manfaat: Menyediakan fungsi pemetaan string label dari jenis intent pencarian serta mesin deteksi penolakan berbasis kecocokan token (*Refusal Pattern Matching*). File ini bertindak sebagai gerbang validasi akhir untuk menganalisis apakah jawaban yang dihasilkan oleh LLM bersifat menolak (*refusal response*) karena ketiadaan data, ambiguitas, atau di luar domain pembahasan (Out-Of-Domain), sehingga sistem dapat mengambil keputusan kompensasi UX yang tepat pada layer hilir.

Referensi & Dependensi:
- Guardrailing LLM Refusals: https://docs.cohere.com/docs/guardrails
- Global Message Outlines: `app.messages`
- Central Intent Domain: `app.services.query_intent.QueryIntent`
"""

import re

from app import messages
from app.services.query_intent import QueryIntent, QueryIntentKind, normalize_query_text

# Impor pustaka subsistem mitigasi batas kepercayaan (Confidence Boundary Subsystem)
from app.services.rag_confidence import (
    build_low_confidence_message,
    build_mid_confidence_follow_up,
    build_mid_confidence_message,
    is_mid_confidence_score,
    should_offer_mid_confidence_response,
)

# Impor pustaka subsistem manajemen pembentukan jendela konteks prompt RAG (Context Builder Subsystem)
from app.services.rag_context import (
    ContextLimits,
    balance_multi_surah_chunks,
    build_grounded_answer_override,
    build_clarification_options,
    build_context,
    build_direct_quran_metadata_answer,
    build_direct_surah_metadata_answer,
    build_follow_up,
    build_help_response,
    build_missing_context_response,
    build_missing_surah_response,
    build_pesan_moral_grounded,
    build_reference_metadata_summary,
    build_reference_signature,
    build_referensi,
    merge_answer_with_metadata_summary,
    build_static_response,
    build_surah_alias_metadata_answer,
    build_system_identity_answer,
    deduplicate_chunks,
    detect_answer_mode,
    filter_chunks_by_intent,
    prioritize_history_references_for_followup,
    query_requests_verse_reference,
    resolve_top_k,
    resolve_user_reference_limit,
    select_user_references,
)

# Impor pustaka subsistem pelacakan memori riwayat percakapan sesi (Session History Tracking Subsystem)
from app.services.rag_history import (
    build_history_anchor,
    extract_history_topic_keywords,
    extract_last_surah_mention,
    build_recent_history_window,
    build_riwayat,
    extract_last_reference,
    looks_like_followup_query,
    should_use_history_for_query,
)

# Impor pustaka subsistem verifikasi keandalan rujukan klaim ayat (Citation & Verification Subsystem)
from app.services.rag_references import (
    align_answer_citations,
    answer_mentions_reference,
    extract_allowed_history_reference_keys,
    extract_reference_keys_from_text,
    normalize_reference_surah_key,
    remove_unsupported_reference_mentions,
    select_answer_aligned_references,
    validate_answer_claims_against_references,
    validate_summary_claims_against_history,
)

# Impor pustaka subsistem pembentukan ringkasan data percakapan (Conversation Summary Subsystem)
from app.services.rag_summary import (
    build_history_only_summary,
    iter_summary_tokens,
    strip_reference_mentions_for_summary,
)

# Impor pustaka subsistem sanitasi dan pascapemrosesan string teks jawaban (Text Post-Processing Subsystem)
from app.services.rag_text import (
    clip_text,
    clip_text_by_sentence,
    postprocess_answer_by_mode,
    sanitize_llm_output,
)

# Inisialisasi token string global untuk pesan fallback penolakan sistem
NO_DATA_MESSAGE = messages.NO_DATA_MESSAGE
LOW_RELEVANCE_MESSAGE = messages.LOW_RELEVANCE_MESSAGE
SESSION_BUDGET_EXCEEDED_MESSAGE = messages.SESSION_BUDGET_EXCEEDED_MESSAGE


def query_kind_label(intent: QueryIntent) -> str:
    """
    Mengonversi tipe enum QueryIntentKind internal sistem menjadi string label representasi bahasa Indonesia yang ramah pengguna.
    Tujuan: Digunakan untuk kebutuhan standarisasi pencatatan log (logging), pemantauan analitik intent, atau pelabelan metadata di sisi klien.
    """
    mapping = {
        QueryIntentKind.ASK_CONVERSATION_SUMMARY: "query summary percakapan",
        QueryIntentKind.ASK_SYSTEM_IDENTITY: "query identitas sistem",
        QueryIntentKind.ASK_AYAT_SPESIFIK: "query ayat spesifik",
        QueryIntentKind.ASK_TAFSIR_SURAH: "query tafsir surah",
        QueryIntentKind.ASK_KISAH: "query kisah",
        QueryIntentKind.ASK_SURAH_METADATA: "query metadata surah",
        QueryIntentKind.ASK_ENTITY_ALIAS: "query alias entitas",
        QueryIntentKind.ASK_QURAN_METADATA: "query metadata quran",
    }
    # Menjadikan string 'query tematik' sebagai nilai bawaan (fallback) jika entri kunci tipe tidak ditemukan di kamus mapping
    return mapping.get(intent.kind, "query tematik")


def is_refusal_answer(answer_text: str) -> bool:
    """
    Menganalisis secara komprehensif apakah string teks jawaban dari LLM berisi konten penolakan (refusal content) terhadap kueri user.
    Tujuan: Mendeteksi indikasi ketidakmampuan model dalam menjawab (baik karena data kosong, pertanyaan melompat domain, atau kueri terlalu ambigu) melalui metode pencocokan kembar (*multi-token markers and regex matching*).
    """
    normalized = normalize_query_text(answer_text)
    raw_normalized = re.sub(r"\s+", " ", (answer_text or "").lower()).strip()
    
    # Kumpulan token penanda (markers) yang diklasifikasikan secara semantik berdasarkan skenario kegagalan kognitif LLM
    refusal_markers = (
        # --- PENOLAKAN KARENA DATA TIDAK ADA ---
        "tidak menemukan ayat", "tidak menemukan ayat dalam sumber", "saya tidak menemukan ayat",
        "mohon maaf, saya tidak menemukan ayat", "tidak ada ayat yang secara spesifik",
        "belum menemukan penjelasan spesifik", "tidak ada penjelasan spesifik",
        "belum memiliki data ayat", "belum menemukan rujukan ayat", "tidak menemukan referensi",
        "tidak memiliki data mengenai", "tidak memiliki informasi", "tidak ada informasi spesifik",
        "teks yang diberikan tidak memuat", "konteks tidak menyebutkan", "rujukan tidak membahas",
        "tidak tercantum dalam referensi", "tidak ada dalam data sistem", "belum ada rujukan",
        
        # --- PENOLAKAN KARENA OUT-OF-DOMAIN (OOD) ---
        "di luar domain", "di luar jangkauan", "tidak relevan dengan", "tidak ada kaitan",
        "fokus saya adalah membantu pembahasan terkait al quran", "fokus pembahasan al quran",
        "sebagai asisten al", "sebagai asisten tanya", "saya adalah asisten",
        "saya hanya dapat menjawab berdasarkan", "saya tidak dapat menjawab pertanyaan di luar",
        "hanya berfokus pada al-qur'an", "bukan merupakan kewenangan saya",
        
        # --- PENOLAKAN KARENA AMBIGUITAS/SKOR RENDAH ---
        "silakan coba kata kunci lain", "belum menemukan rujukan ayat yang cukup",
        "kurang cukup untuk menjawab", "informasi terbatas", "tidak memadai untuk menjawab",
        "mohon perjelas pertanyaan", "maaf, pertanyaan Anda kurang spesifik",
    )
    
    # Langkah 1: Periksa kecocokan substring langsung pada teks ternormalisasi dasar dan teks spasial rapi
    if any(marker in normalized or marker in raw_normalized for marker in refusal_markers):
        return True
        
    # Langkah 2: Gunakan ekspresi reguler (RegEx) sebagai jaring pengaman (fail-safe) untuk mendeteksi variasi kata berimbuhan di tengah kalimat
    return bool(
        re.search(
            r"\btidak\s+\w*\s*penjelasan\s+spesifik\b",
            raw_normalized,
        )
    )