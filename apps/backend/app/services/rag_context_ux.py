"""
Why: File ini bertanggung jawab atas pembentukan pengalaman pengguna (UX/UI Response Formatting Layer) dengan menyusun teks respons statik, dinamis, opsi klarifikasi, dan pesan bantuan.
Kegunaan & Manfaat: Menyediakan fungsi pabrikasi respons untuk kasus-kasus khusus (seperti penanganan kondisi hilangnya konteks surah/ayat, ekstraksi cepat metadata juz/halaman global tanpa LLM, serta klasterisasi opsi tombol klarifikasi interaktif bagi frontend). File ini juga mengelola fungsi pembekuan bypass statik (override) untuk memberikan hak kendali penuh ke LLM agar respons percakapan yang dihasilkan mengalir secara natural dan tidak robotik.

Referensi & Dependensi:
- UX Engineering in Conversational AI: https://fastapi.tiangolo.com/tutorial/response-model/
- Global Messages Configuration: `app.messages`
- Schema Response Contract: `app.models.schemas.ReferensiItem`
"""

import re

from app import messages
from app.models.schemas import ReferensiItem
from app.services.query_intent import QueryIntent, QueryIntentKind, normalize_query_text
from app.services.rag_context_policy import query_requests_verse_reference
from app.services.rag_text import clip_text
from app.services.surah_utils import resolve_surah_number, resolve_total_ayat, sanitize_runtime_text

# Penarikan profil pesan statik dan daftar petunjuk operasional dari global messages konfigurasi
_STATIC_RESPONSE_PROFILES = messages.STATIC_RESPONSE_PROFILES
_HELP_CAPABILITIES = messages.HELP_CAPABILITIES
_HELP_EXAMPLES = messages.HELP_EXAMPLES


def build_static_response(kind: str) -> str:
    """
    Mengambil dan menyatukan komponen teks profil respons statik berdasarkan kategori kunci (kind) yang dicari.
    Tujuan: Menyediakan jawaban cepat instan untuk request non-RAG guna mereduksi beban komputasi pemanggilan API LLM.
    """
    parts = _STATIC_RESPONSE_PROFILES.get(kind, ())
    return " ".join(part.strip() for part in parts if part.strip()).strip()


def build_help_response() -> str:
    """
    Menyusun teks panduan bantuan (help desk response) yang memuat informasi kapabilitas sistem beserta contoh kueri operasional.
    Tujuan: Memberikan navigasi yang jelas bagi pengguna baru agar dapat memetakan format kueri Al-Qur'an secara presisi.
    """
    capability_lines = "\n".join(f"- {item}" for item in _HELP_CAPABILITIES)
    example_lines = "\n".join(f"- {item}" for item in _HELP_EXAMPLES)
    return (
        "Saya bisa membantu dalam beberapa bentuk berikut:\n"
        f"{capability_lines}\n\n"
        "Contoh pertanyaan:\n"
        f"{example_lines}"
    )


def build_missing_surah_response(explicit_ayat: int) -> tuple[str, list[str]]:
    """
    Menangani kondisi edge-case di mana pengguna menyebutkan nomor ayat tetapi melupakan nama surahnya.
    Tujuan: Mengembalikan pesan peringatan ramah pengguna (user-friendly alert) sekaligus menyajikan opsi klarifikasi tombol interaktif di frontend.
    """
    ayat_label = max(1, int(explicit_ayat))
    answer = messages.build_missing_surah_message(ayat_label)
    clarification_options = [
        f"Sebutkan nama surah untuk ayat {ayat_label}.",
        "Sebutkan apakah Anda ingin tafsir ringkas atau penjelasan tematik ayatnya.",
        "Jika ini lanjutan obrolan, lanjutkan pada sesi yang masih memuat surah sebelumnya.",
    ]
    return answer, clarification_options


def build_missing_context_response() -> tuple[str, list[str]]:
    """
    Menangani kondisi ekstrem di mana kueri lanjutan pengguna tidak memiliki bobot semantik maupun kata kunci surah/ayat yang dapat dilacak.
    Tujuan: Menjalankan fail-fast response dengan meminta parameter spesifik agar sistem tidak melakukan pencarian buta (blank search).
    """
    answer = messages.build_missing_context_message()
    clarification_options = [
        "Sebutkan nama surah dan nomor ayat yang ingin dibahas.",
        "Sebutkan tema yang ingin dijelaskan, misalnya sabar, zakat, atau riba.",
        "Sebutkan apakah Anda ingin tafsir ringkas, ayat terkait, atau metadata ayat.",
    ]
    return answer, clarification_options


def build_system_identity_answer() -> str:
    """Mengembalikan string statik profil identitas dan batasan operasional bot asisten Al-Qur'an."""
    return messages.SYSTEM_IDENTITY_MESSAGE


def build_surah_alias_metadata_answer(intent: QueryIntent, pertanyaan: str) -> str:
    """
    Menangani permintaan pencarian nama lain (alias) dari sebuah surah apabila data tersebut tidak tersedia di database internal.
    Tujuan: Menerapkan prinsip kejujuran sistem (grounded constraints) untuk menolak memberikan spekulasi atau tebakan liar di luar korpus data.
    """
    surah_label = sanitize_runtime_text(intent.explicit_surah or "surah tersebut")
    normalized_query = normalize_query_text(pertanyaan)
    asks_reference = query_requests_verse_reference(normalized_query) or ("eksplisit" in normalized_query)
    if asks_reference:
        return (
            f"Dalam data sistem yang tersedia saat ini, saya belum menemukan metadata alias "
            f"resmi untuk Surah {surah_label} and belum menemukan ayat yang secara eksplisit "
            "menyebut nama lain surah tersebut. Karena itu, saya tidak akan menebak atau "
            "memaksakan rujukan yang tidak didukung data sistem."
        )
    return (
        f"Dalam data sistem yang tersedia saat ini, saya belum menemukan metadata alias resmi "
        f"untuk Surah {surah_label}. Karena itu, saya tidak akan menebak nama lainnya."
    )


def build_direct_surah_metadata_answer(intent: QueryIntent, pertanyaan: str) -> str:
    """
    Mengekstraksi dan menyusun jawaban metadata surah (nomor urut dan total ayat) secara langsung dari utilitas lokal tanpa LLM.
    Tujuan: Menghemat token window dan mempercepat latensi waktu tunggu (response time) untuk kueri metadata dasar struktural.
    """
    surah_label = sanitize_runtime_text(intent.explicit_surah or "")
    if not surah_label:
        return ""

    requested = set(intent.requested_metadata_fields or [])
    if not requested:
        return ""

    lines: list[str] = []

    if "surah" in requested:
        surah_number = resolve_surah_number(surah_label)
        if surah_number is not None:
            lines.append(f"Surah {surah_label} adalah surah ke-{surah_number}.")

    if "jumlah_ayat" in requested:
        total_ayat = resolve_total_ayat(surah_label)
        if total_ayat is not None:
            lines.append(f"Surah {surah_label} terdiri dari {total_ayat} ayat.")

    if not lines:
        return ""

    # Menyesuaikan kombinasi keluaran string berdasarkan kelengkapan field metadata yang berhasil diselesaikan
    normalized_query = normalize_query_text(pertanyaan)
    if "surah" in requested and "jumlah_ayat" in requested and len(lines) == 2:
        return " ".join(lines)
    if "jumlah ayat" in normalized_query and len(lines) == 1:
        return lines[0]
    return " ".join(lines)


def build_direct_quran_metadata_answer(
    intent: QueryIntent,
    pertanyaan: str,
    referensi: list[ReferensiItem] | None = None,
) -> str:
    """
    Menyusun jawaban agregasi komprehensif terkait metadata global Al-Qur'an (seperti total juz, halaman standar mushaf, dan total seluruh ayat).
    Tujuan: Menyediakan gerbang data deterministik instan yang bersumber dari konsensus riwayat standar (Kemenag) untuk meminimalkan halusinasi angka oleh model bahasa.
    """
    refs = referensi or []
    if not refs:
        return ""

    requested = set(intent.requested_metadata_fields or [])
    if not requested:
        return ""
    
    global_answers = []
    if "jumlah_surah" in requested:
        global_answers.append("Al-Qur'an terdiri dari 114 Surah.")
    if "jumlah_juz" in requested:
        global_answers.append("Al-Qur'an terdiri dari 30 Juz.")
    if "jumlah_halaman" in requested and not intent.explicit_surah:
        global_answers.append("Al-Qur'an versi standar (Mushaf Madinah/Kemenag) terdiri dari 604 halaman.")
    if "jumlah_ayat_quran" in requested:
        global_answers.append("Al-Qur'an terdiri dari 6236 ayat menurut riwayat Hafsh 'an 'Asim (Standar Kemenag).")
    
    if global_answers:
        return " ".join(global_answers)
        
    explicit_surah = sanitize_runtime_text(intent.explicit_surah or "")

    # Melakukan langkah penggabungan (aggregation) terstruktur khusus untuk metadata tingkat surah tunggal
    if explicit_surah and any(k in requested for k in ["kategori_surah", "arti_surah", "jumlah_ayat", "surah"]):
        agg_parts = []
        
        if "arti_surah" in requested:
            arti = next((ref.arti_surah for ref in refs if ref.arti_surah), None)
            if arti:
                agg_parts.append(f"Arti dari namanya adalah '{arti}'.")
            else:
                agg_parts.append("Saya belum menemukan arti namanya secara pasti.")
                
        if "surah" in requested:
            surah_number = resolve_surah_number(explicit_surah)
            if surah_number is not None:
                agg_parts.append(f"Surah ini adalah surah ke-{surah_number}.")
                
        if "kategori_surah" in requested:
            kategori = next((ref.kategori_surah for ref in refs if ref.kategori_surah), None)
            if kategori:
                agg_parts.append(f"Termasuk ke dalam kategori surah {kategori}.")
            else:
                agg_parts.append("Saya belum menemukan metadata kategorinya secara pasti.")
                
        if "jumlah_ayat" in requested:
            total_ayat = resolve_total_ayat(explicit_surah)
            if total_ayat is not None:
                agg_parts.append(f"Terdiri dari {total_ayat} ayat.")
                
        if agg_parts:
            return f"Mengenai Surah {explicit_surah}: " + " ".join(agg_parts)

    # Penyusunan string baris posisi koordinat ayat (pemetaan relasi posisi juz dan halaman mushaf)
    lines: list[str] = []
    normalized_query = normalize_query_text(pertanyaan)
    max_refs = min(3, len(refs))

    for ref in refs[:max_refs]:
        parts: list[str] = []
        if "juz" in requested and ref.juz:
            parts.append(f"juz {ref.juz}")
        if "halaman" in requested and ref.halaman:
            parts.append(f"halaman {ref.halaman}")
        if not parts:
            continue
        lines.append(
            f"Surah {ref.surah} ayat {ref.ayat} berada pada {' dan '.join(parts)}."
        )

    if lines:
        return " ".join(lines)

    if "juz" in requested or "halaman" in requested:
        return (
            "Saya belum menemukan metadata juz atau halaman yang cukup jelas dari rujukan "
            "yang terambil untuk pertanyaan ini."
        )

    if "ayat" in requested and "ayat tentang" in normalized_query:
        return ""

    return ""


def build_reference_metadata_summary(
    intent: QueryIntent,
    referensi: list[ReferensiItem] | None = None,
) -> str:
    """
    Membangun string ringkasan data teknis (juz, halaman, urutan surah) dari item rujukan utama (lead reference token).
    Tujuan: Memberikan konteks informasi penjelas lokasi fisik mushaf untuk rujukan utama hasil retrieval.
    """
    refs = referensi or []
    if not refs:
        return ""
    if intent.kind in {
        QueryIntentKind.ASK_CONVERSATION_SUMMARY,
        QueryIntentKind.ASK_SYSTEM_IDENTITY,
        QueryIntentKind.ASK_SURAH_METADATA,
        QueryIntentKind.ASK_ENTITY_ALIAS,
    }:
        return ""

    lead = refs[0]
    if intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK:
        parts = [f"nama surah {lead.surah}"]
        surah_number = resolve_surah_number(lead.surah)
        if surah_number is not None:
            parts.append(f"nomor surah {surah_number}")
        parts.append(f"nomor ayat {lead.ayat}")
        if lead.juz:
            parts.append(f"juz {lead.juz}")
        if lead.halaman:
            parts.append(f"halaman {lead.halaman}")
        return "Metadata rujukan utama: " + ", ".join(parts) + "."

    parts = [f"Surah {lead.surah} ayat {lead.ayat}"]
    if lead.juz:
        parts.append(f"juz {lead.juz}")
    if lead.halaman:
        parts.append(f"halaman {lead.halaman}")

    return "Metadata rujukan utama: " + ", ".join(parts) + "."


def _first_sentence(text: str) -> str:
    """Mengekstraksi kalimat pertama dari blok teks terjemahan atau tafsir untuk kebutuhan cuplikan teks pendek (snapping)."""
    normalized = sanitize_runtime_text(text)
    if not normalized:
        return ""
    match = re.search(r"^(.+?[.!?])(?:\s|$)", normalized)
    sentence = match.group(1) if match else normalized
    return clip_text(sentence.strip(), 230)


def _normalize_sentence_start(text: str) -> str:
    """Mengubah karakter awal huruf pada sebuah kalimat menjadi huruf kecil (lowercasing start-token)."""
    value = (text or "").strip()
    if not value:
        return ""
    return value[0].lower() + value[1:] if len(value) > 1 else value.lower()


def build_grounded_answer_override(
    intent: QueryIntent,
    referensi: list[ReferensiItem] | None = None,
) -> str:
    """
    [DEACTIVATED / BYPASS LOGIC] Fungsi pengambilalihan teks jawaban secara kaku menggunakan templat lokal.
    WHY: Dinonaktifkan (selalu kembalikan string kosong) agar jawaban hasil LLM (yang natural dan utuh) tidak ditimpa/dioverride oleh teks template statik di akhir stream.
    """
    return ""


def merge_answer_with_metadata_summary(
    answer_text: str,
    intent: QueryIntent,
    referensi: list[ReferensiItem] | None = None,
) -> str:
    """
    [DEACTIVATED / BYPASS LOGIC] Fungsi penggabungan paksa teks ringkasan metadata ke ekor string jawaban LLM.
    WHY: Dinonaktifkan (kembali ke answer asli) karena format metadata sekarang dileburkan secara lebih natural ke dalam respon LLM melalui llm_prompts agar UX lebih mengalir dan tidak robotik.
    """
    return (answer_text or "").strip()


def build_follow_up(intent: QueryIntent, referensi: list[ReferensiItem] | None = None) -> str:
    """
    [DEACTIVATED / BYPASS LOGIC] Fungsi perakit teks pertanyaan lanjutan (follow-up query generator).
    WHY: Dinonaktifkan (selalu string kosong). LLM diinstruksikan untuk memunculkan pertanyaan follow-up secara luwes di dalam teks jawabannya sendiri sehingga Frontend tidak lagi menampilkan UI ikon/kotak follow_up bawaan yang kaku.
    """
    return ""


def _extract_grounded_message_snippet(referensi: ReferensiItem) -> str:
    """Mengekstraksi satu kalimat pertama dari tafsir wajiz atau terjemahan rujukan utama dan memotongnya hingga batas aman 180 karakter."""
    base_text = (referensi.tafsir_wajiz or referensi.terjemahan or "").strip()
    if not base_text:
        return ""
    sentences = re.split(r"(?<=[.!?])\s+", base_text)
    first = next((sentence.strip() for sentence in sentences if sentence.strip()), "")
    snippet = first or base_text
    return clip_text(snippet, 180)


def build_pesan_moral_grounded(
    intent: QueryIntent,
    referensi: list[ReferensiItem] | None = None,
) -> str:
    """
    Mengekstraksi dan menyusun penanda pesan moral orisinal (grounded moral message) yang diambil langsung dari sari pati teks rujukan.
    Tujuan: Menyajikan nilai inti intisari ayat pada field independen khusus untuk diolah oleh UI widget di frontend aplikasi.
    """
    refs = referensi or []
    if not refs:
        return ""
    if intent.kind in {
        QueryIntentKind.ASK_CONVERSATION_SUMMARY,
        QueryIntentKind.ASK_SYSTEM_IDENTITY,
        QueryIntentKind.ASK_SURAH_METADATA,
        QueryIntentKind.ASK_ENTITY_ALIAS,
        QueryIntentKind.ASK_QURAN_METADATA,
    }:
        return ""
    lead = refs[0]
    snippet = _extract_grounded_message_snippet(lead)
    if not snippet:
        return ""
    return f"Pesan moral (berdasarkan {lead.surah}:{lead.ayat}): {snippet}"


def build_clarification_options(
    intent: QueryIntent,
    referensi: list[ReferensiItem] | None = None,
) -> list[str]:
    """
    Menghasilkan daftar opsi tombol klarifikasi interaktif (quick replies/clarification chips) yang disesuaikan secara dinamis dengan jenis intent dan rujukan terambil.
    Tujuan: Membantu memandu pengguna dalam mempersempit atau memperdalam eksplorasi topik bahasan ayat secara instan tanpa perlu mengetik kueri panjang dari awal.
    """
    refs = referensi or []
    if intent.kind in {
        QueryIntentKind.ASK_CONVERSATION_SUMMARY,
        QueryIntentKind.ASK_SYSTEM_IDENTITY,
        QueryIntentKind.ASK_SURAH_METADATA,
        QueryIntentKind.ASK_ENTITY_ALIAS,
        QueryIntentKind.ASK_QURAN_METADATA,
    }:
        return []

    if not refs:
        # Menghasilkan opsi klarifikasi dinamis berdasarkan query pengguna (kasus zero-references fallback)
        topic = intent.normalized_query or "topik ini"
        if intent.kind == QueryIntentKind.ASK_KISAH:
            return [
                f"Sebutkan tokoh atau peristiwa spesifik dalam kisah {topic}.",
                f"Tanyakan hikmah atau pelajaran dari kisah {topic}.",
                "Sebutkan nama surah yang memuat kisah tersebut jika Anda tahu.",
            ]
        if intent.kind == QueryIntentKind.ASK_TEMA:
            return [
                f"Perjelas fokus hukum/aturan terkait {topic}.",
                f"Perjelas fokus hikmah atau nilai moral dari {topic}.",
                f"Sebutkan kondisi atau penerapan praktis dari {topic} yang ingin dibahas.",
            ]
        return [
            f"Perjelas fokus hukum terkait {topic}.",
            f"Perjelas fokus hikmah atau pelajaran dari {topic}.",
            "Gunakan kata kunci yang lebih spesifik agar pencarian lebih akurat.",
        ]

    lead = refs[0]
    label = f"{lead.surah}:{lead.ayat}"

    # Profil pemetaan opsi klarifikasi standar yang disesuaikan berdasarkan variasi jenis kategori intent pencarian aktif
    option_profiles: dict[QueryIntentKind | str, tuple[str, str, str]] = {
        QueryIntentKind.ASK_AYAT_SPESIFIK: (
            f"Fokus tafsir ringkas dari {label}.",
            f"Fokus kaitan {label} dengan ayat tema terkait.",
            f"Fokus penerapan nilai utama dari {label} dalam kondisi saat ini.",
        ),
        QueryIntentKind.ASK_KISAH: (
            f"Fokus urutan peristiwa utama pada rujukan {label}.",
            f"Fokus hikmah/ibrah yang paling menonjol dari {label}.",
            "Fokus penerapan pelajaran kisah pada kondisi saat ini.",
        ),
        QueryIntentKind.ASK_TAFSIR_SURAH: (
            "Fokus perbandingan poin utama antar ayat rujukan.",
            "Fokus hikmah utama yang paling relevan untuk pengguna.",
            "Fokus penerapan praktis berdasarkan tafsir rujukan.",
        ),
        "default": (
            f"Fokus hukum inti berdasarkan rujukan {label}.",
            f"Fokus hikmah utama dari rujukan {label}.",
            "Fokus penerapan praktis yang paling relevan saat ini.",
        ),
    }
    return list(option_profiles.get(intent.kind, option_profiles["default"]))