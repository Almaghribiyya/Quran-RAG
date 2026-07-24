"""
Katalog pesan user-facing backend.
Tujuan: Menyatukan seluruh copy respons API dan guardrail RAG agar konsisten,
mudah diaudit, dan tidak tercecer di banyak modul.
"""

from __future__ import annotations

from typing import Any

GENERIC_INVALID_REQUEST_MESSAGE = (
    "Permintaan tidak dapat diproses. Periksa data yang dikirim lalu coba lagi."
)
VALIDATION_INVALID_REQUEST_MESSAGE = (
    "Format permintaan tidak valid. Periksa data Anda lalu coba lagi."
)
RATE_LIMIT_MESSAGE = "Terlalu banyak permintaan. Tunggu sebentar lalu coba lagi."
INTERNAL_SERVER_ERROR_MESSAGE = "Terjadi gangguan internal pada sistem."

AUTH_TOKEN_MISSING_MESSAGE = (
    "Token autentikasi tidak ditemukan. Silakan login terlebih dahulu."
)
AUTH_TOKEN_CLOCK_SKEW_MESSAGE = (
    "Waktu perangkat atau server belum sinkron. "
    "Silakan aktifkan setelan waktu otomatis lalu coba lagi."
)
AUTH_TOKEN_EXPIRED_MESSAGE = "Sesi login telah berakhir. Silakan login ulang."
AUTH_TOKEN_INVALID_MESSAGE = "Token autentikasi tidak valid. Silakan login ulang."
AUTH_TOKEN_VERIFY_FAILED_MESSAGE = (
    "Token autentikasi tidak dapat diverifikasi. Silakan login ulang."
)

HEALTH_ROOT_MESSAGE = (
    "Backend Qur'an RAG aktif. Kunjungi /docs untuk melihat dokumentasi REST API."
)
HEALTH_OK_MESSAGE = "Semua layanan inti backend berjalan normal."
HEALTH_QDRANT_UNAVAILABLE_MESSAGE = (
    "Layanan basis data vektor belum dapat dihubungi."
)
VECTOR_NOT_FOUND_MESSAGE = (
    "Belum ada kandidat referensi dari basis data vektor untuk kueri tersebut."
)

DEV_CUSTOM_TOKEN_DISABLED_MESSAGE = (
    "Endpoint custom token hanya tersedia untuk mode development atau testing."
)
DEV_FIREBASE_ADMIN_MISSING_MESSAGE = (
    "Paket firebase_admin belum terpasang. Silakan instal dependensi backend terlebih dahulu."
)

LLM_FALLBACK_MESSAGE = (
    "Mohon maaf, saya sedang mengalami gangguan saat menyusun jawaban akhir. "
    "Jika tersedia, rujukan ayat terdekat tetap akan ditampilkan agar Anda masih "
    "dapat meninjau konteks yang berhasil ditemukan."
)

NO_DATA_MESSAGE = (
    "Afwan (mohon maaf), saya belum menemukan rujukan ayat yang cukup "
    "untuk menjawab pertanyaan ini secara akurat."
)
LOW_RELEVANCE_MESSAGE = (
    "Afwan (mohon maaf), fokus saya adalah membantu pembahasan terkait Al-Qur'an. "
    "Pertanyaan Anda tampaknya berada di luar fokus tersebut atau saya belum menemukan "
    "rujukan ayat yang cukup relevan. Silakan coba kata kunci lain yang lebih spesifik."
)
SESSION_BUDGET_EXCEEDED_MESSAGE = (
    "Sesi obrolan ini sudah mencapai batas kapasitas agar percakapan tetap stabil. "
    "Silakan lanjutkan dengan membuat sesi obrolan baru."
)

MID_CONFIDENCE_MESSAGE_PREFIX = (
    "Afwan (mohon maaf), saya menemukan indikasi ayat yang terkait, tetapi tingkat "
    "relevansinya belum cukup kuat untuk menyimpulkan jawaban secara pasti."
)
MID_CONFIDENCE_NO_REFERENCE_MESSAGE = (
    "Afwan (mohon maaf), saya belum menemukan rujukan ayat yang cukup relevan "
    "untuk menjawab pertanyaan ini secara aman."
)
MID_CONFIDENCE_NO_REFERENCE_FOLLOW_UP = (
    "Silakan perjelas maksud pertanyaan agar saya dapat mencari ayat yang lebih tepat."
)
SUMMARY_CONTINUATION_MESSAGE = (
    "Silakan pilih satu poin jika Anda ingin saya lanjutkan pembahasan lebih mendalam."
)

STATIC_RESPONSE_PROFILES: dict[str, tuple[str, ...]] = {
    "greeting": (
        "Wa'alaikumsalam, saya siap membantu terkait ayat, surah, tafsir, kisah, atau tema dalam Al-Qur'an.",
        "Silakan sebutkan surah, ayat, atau topik yang ingin Anda bahas.",
    ),
    "gratitude": (
        "Sama-sama.",
        "Jika Anda ingin, saya bisa lanjutkan dengan tafsir ayat, ringkasan surah, atau pencarian tema tertentu dalam Al-Qur'an.",
    ),
    "acknowledgement": (
        "Baik.",
        "Silakan lanjutkan dengan surah, ayat, atau tema Al-Qur'an yang ingin Anda tanyakan.",
    ),
    "out_of_domain": (
        "Afwan (mohon maaf), pertanyaan ini berada di luar fokus pembahasan Al-Qur'an yang saya layani.",
        "Jika Anda ingin, silakan ubah pertanyaan ke bentuk yang terkait surah, ayat, tafsir, kisah nabi, atau tema Al-Qur'an.",
    ),
    "sensitive_refusal": (
        "Afwan (mohon maaf), saya tidak dapat membantu pertanyaan yang berpotensi melegitimasi tindakan berbahaya atau penggunaan harta yang tidak halal.",
        "Jika Anda ingin, saya bisa membantu dengan pembahasan yang aman, seperti nilai etika umum, taubat, atau prinsip menjauhi kezaliman dalam Al-Qur'an.",
    ),
}

HELP_CAPABILITIES: tuple[str, ...] = (
    "Mencari ayat dari surah dan nomor ayat tertentu.",
    "Menjelaskan tafsir ringkas suatu ayat atau beberapa ayat awal/akhir surah.",
    "Merangkum tema seperti sabar, riba, zakat, tauhid, atau akhlak.",
    "Menjawab metadata yang tersedia seperti juz, halaman, atau kategori surah.",
)

HELP_EXAMPLES: tuple[str, ...] = (
    "Tafsir Surah Al-A'la ayat 1",
    "Sebutkan 5 ayat terakhir Surah Al-A'la",
    "Ayat tentang sabar",
    "Surah apa yang menjelaskan larangan riba?",
)

SYSTEM_IDENTITY_MESSAGE = (
    "Qur'an RAG adalah asisten tanya jawab khusus Al-Qur'an yang adaptif, "
    "didukung oleh database Tafsir Kemenag RI dan teknologi pencarian semantik modern.\n\n"
    "Manfaat aplikasi ini mencakup:\n"
    "- **Transparansi**: Memberikan rujukan ayat dan metadata (juz, halaman) secara akurat atau mengakui jika data tidak tersedia.\n\n"
    "Yang bisa saya bantu:\n"
    "- Menjelaskan tafsir ayat, kisah nabi (ibrah), dan tema-tema tematik (zakat, sabar, hukum, dll).\n"
    "- Memberikan rujukan ayat spesifik beserta metadata rincinya, termasuk jumlah surah dan kelengkapan lainnya.\n\n"
    "Batasan: Jawaban saya murni berbasis data teks yang tersedia; saya tidak memberikan fatwa pribadi atau menambahkan informasi di luar sumber rujukan."
)


def build_validation_error_message(errors: list[dict[str, Any]] | None) -> str:
    if not errors:
        return VALIDATION_INVALID_REQUEST_MESSAGE

    first = errors[0] if isinstance(errors[0], dict) else {}
    loc = [str(item).lower() for item in (first.get("loc") or [])]
    loc_text = ".".join(loc)
    msg = str(first.get("msg") or "").strip().lower()
    ctx = first.get("ctx") if isinstance(first.get("ctx"), dict) else {}

    if any(token in loc_text for token in ("pertanyaan", "question", "query")):
        min_length = int(ctx.get("min_length") or 0) if ctx else 0
        max_length = int(ctx.get("max_length") or 0) if ctx else 0
        if "at least" in msg or "too short" in msg or min_length > 1:
            if min_length > 1:
                return f"Pertanyaan terlalu pendek. Minimal {min_length} karakter."
            return (
                "Pertanyaan belum boleh kosong. "
                "Silakan tuliskan pertanyaan Anda terlebih dahulu."
            )
        if "at most" in msg or "too long" in msg or max_length > 0:
            limit = max_length or 500
            return f"Pertanyaan terlalu panjang. Maksimal {limit} karakter."
        return "Format pertanyaan tidak valid. Silakan periksa input Anda."

    if "top_k" in loc_text or "topk" in loc_text:
        return "Nilai top_k tidak valid. Gunakan angka antara 1 sampai 5."

    if any(token in loc_text for token in ("riwayat_percakapan", "history", "chat_history")):
        return (
            "Format riwayat percakapan tidak valid. "
            "Silakan mulai sesi baru lalu kirim ulang pertanyaan Anda."
        )

    if "session_total_chars" in loc_text:
        return (
            "Informasi panjang sesi tidak valid. "
            "Silakan kirim ulang pertanyaan Anda."
        )

    if "session_total_tokens" in loc_text:
        return (
            "Informasi token sesi tidak valid. "
            "Silakan kirim ulang pertanyaan Anda."
        )

    if any(token in loc_text for token in ("peran", "role")):
        return "Format peran percakapan tidak valid. Gunakan `user` atau `ai`."

    if any(token in loc_text for token in ("konten", "content")):
        return "Isi salah satu riwayat percakapan tidak valid."

    if "include_full_vector" in loc_text:
        return "Nilai include_full_vector tidak valid."

    if "vector_preview_size" in loc_text:
        return "Nilai vector_preview_size tidak valid."

    return VALIDATION_INVALID_REQUEST_MESSAGE


def build_dev_firebase_init_failed_message(reason: str) -> str:
    return (
        "Inisialisasi Firebase untuk kebutuhan testing gagal. "
        f"Detail: {reason}"
    )


def build_dev_custom_token_create_failed_message(reason: str) -> str:
    return (
        "Pembuatan custom token Firebase untuk testing gagal. "
        f"Detail: {reason}"
    )


def build_missing_surah_message(ayat_label: int) -> str:
    return (
        "Afwan (mohon maaf), saya membutuhkan nama surah terlebih dahulu agar bisa menjelaskan ayat yang Anda maksud. "
        f"Silakan sebutkan nama surah untuk ayat {ayat_label} tersebut."
    )


def build_missing_context_message() -> str:
    return (
        "Afwan (mohon maaf), saya membutuhkan konteks yang lebih spesifik agar jawaban tetap akurat. "
        "Silakan sebutkan surah, ayat, atau tema yang ingin dilanjutkan."
    )


def build_quran_metadata_no_data_message(surah: str) -> str:
    return (
        f"Afwan (mohon maaf), saya belum menemukan metadata yang cukup untuk Surah {surah} "
        "sesuai rincian yang Anda minta. Silakan perjelas apakah Anda ingin nomor surah, jumlah ayat, juz, halaman, atau kategori surah."
    )


def build_specific_verse_no_data_message(surah: str, ayat: int) -> str:
    return (
        f"Afwan (mohon maaf), saya belum menemukan konteks yang cukup untuk Surah {surah} ayat {ayat}. "
        "Silakan pastikan nomor ayatnya benar atau minta tafsir atau ringkasan surahnya."
    )


def build_surah_tafsir_no_data_message(surah: str) -> str:
    return (
        f"Afwan (mohon maaf), saya belum menemukan rujukan yang cukup untuk menjelaskan Surah {surah} "
        "sesuai fokus pertanyaan Anda. Silakan perjelas ayat, bagian awal atau akhir, atau tema yang ingin dibahas."
    )


def build_low_confidence_with_reference_message(
    surah: str,
    ayat: int,
    snippet: str,
    focus_hint: str,
) -> str:
    return (
        "Afwan (mohon maaf), saya belum menemukan rujukan ayat yang cukup kuat "
        "untuk menjawab pertanyaan ini secara spesifik.\n\n"
        f"Rujukan terdekat: Surah {surah}:{ayat} "
        f"(\"{snippet}\").\n\n"
        f"Silakan coba perjelas {focus_hint} agar pencarian lebih tepat."
    )


def build_low_confidence_without_reference_message(focus_hint: str) -> str:
    return (
        "Afwan (mohon maaf), saya belum menemukan rujukan ayat yang cukup relevan "
        "untuk menjawab pertanyaan ini.\n\n"
        f"Silakan coba perjelas {focus_hint}, atau gunakan kata kunci yang lebih spesifik "
        "terkait topik Al-Qur'an yang ingin Anda bahas."
    )
