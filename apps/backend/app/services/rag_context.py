"""
Why: File ini berfungsi sebagai fasad atau gerbang distribusi utama (Central Interface Component/API Facade) untuk seluruh utilitas RAG Context Management.
Kegunaan & Manfaat: Menyederhanakan impor modul (import clean-up) dengan mengonsolidasikan berbagai fungsi internal dari subsistem penyiapan teks konteks, kebijakan penyaringan (policy guard), dan rekayasa pengalaman pengguna (UX response formatting). File ini memastikan modul eksternal atau layer router/service di atasnya dapat mengakses seluruh komponen siklus RAG secara terpusat melalui satu gerbang manifes.

Referensi & Dependensi:
- Facade Pattern Concept: https://refactoring.guru/design-patterns/facade
- RAG Context Engineering Lifecycle: https://python.langchain.com/docs/concepts/rag/
"""

# Impor fungsi-fungsi pembentuk struktur dasar penulisan dan batasan ukuran jendela konteks (Context Window Context)
from app.services.rag_context_format import ContextLimits, build_context

# Impor fungsionalitas pengambil keputusan kebijaksanaan (Policy Layer) untuk penyaringan, dedup, dan pemeringkatan chunk
from app.services.rag_context_policy import (
    balance_multi_surah_chunks,
    build_reference_signature,
    build_referensi,
    deduplicate_chunks,
    detect_answer_mode,
    filter_chunks_by_intent,
    prioritize_history_references_for_followup,
    query_requests_verse_reference,
    resolve_top_k,
    resolve_user_reference_limit,
    select_user_references,
)

# Impor utilitas pemformatan keluaran akhir (UX/UI Formatting Layer) untuk respon langsung metadata, fallback, dan penataan teks
from app.services.rag_context_ux import (
    build_grounded_answer_override,
    build_clarification_options,
    build_direct_quran_metadata_answer,
    build_direct_surah_metadata_answer,
    build_follow_up,
    build_help_response,
    build_missing_context_response,
    build_missing_surah_response,
    build_reference_metadata_summary,
    build_pesan_moral_grounded,
    merge_answer_with_metadata_summary,
    build_static_response,
    build_surah_alias_metadata_answer,
    build_system_identity_answer,
)

# Deklarasi manifes publik paket eksplisit (Wildcard export protection)
# Tujuan: Menentukan secara ketat fungsi mana saja yang diizinkan untuk diekspos ke luar modul saat dipanggil menggunakan perintah `from package import *`.
__all__ = [
    "ContextLimits",
    "balance_multi_surah_chunks",
    "build_grounded_answer_override",
    "build_clarification_options",
    "build_direct_quran_metadata_answer",
    "build_direct_surah_metadata_answer",
    "build_context",
    "build_follow_up",
    "build_help_response",
    "build_missing_context_response",
    "build_missing_surah_response",
    "build_reference_metadata_summary",
    "build_pesan_moral_grounded",
    "build_reference_signature",
    "build_referensi",
    "merge_answer_with_metadata_summary",
    "build_static_response",
    "build_surah_alias_metadata_answer",
    "build_system_identity_answer",
    "deduplicate_chunks",
    "detect_answer_mode",
    "filter_chunks_by_intent",
    "prioritize_history_references_for_followup",
    "query_requests_verse_reference",
    "resolve_top_k",
    "resolve_user_reference_limit",
    "select_user_references",
]