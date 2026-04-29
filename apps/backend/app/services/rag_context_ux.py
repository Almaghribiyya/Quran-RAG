import re

from app.models.schemas import ReferensiItem
from app.services.query_intent import QueryIntent, QueryIntentKind, normalize_query_text
from app.services.rag_context_policy import query_requests_verse_reference
from app.services.rag_text import clip_text
from app.services.surah_utils import resolve_surah_number, resolve_total_ayat, sanitize_runtime_text


_STATIC_RESPONSE_PROFILES: dict[str, tuple[str, ...]] = {
    "greeting": (
        "Halo, saya siap membantu terkait ayat, surah, tafsir, kisah, atau tema dalam Al-Qur'an.",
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
        "Afwan (mohon maaf), saya adalah asisten tanya jawab khusus domain Al-Qur'an.",
        "Jika Anda ingin, silakan ubah pertanyaan ke bentuk yang terkait surah, ayat, tafsir, kisah nabi, atau tema Al-Qur'an.",
    ),
}

_HELP_CAPABILITIES: tuple[str, ...] = (
    "Mencari ayat dari surah dan nomor ayat tertentu.",
    "Menjelaskan tafsir ringkas suatu ayat atau beberapa ayat awal/akhir surah.",
    "Merangkum tema seperti sabar, riba, zakat, tauhid, atau akhlak.",
    "Menjawab metadata yang tersedia seperti juz, halaman, atau kategori surah.",
)

_HELP_EXAMPLES: tuple[str, ...] = (
    "Tafsir Surah Al-A'la ayat 1",
    "Sebutkan 5 ayat terakhir Surah Al-A'la",
    "Ayat tentang sabar",
    "Surah apa yang menjelaskan larangan riba?",
)


def build_static_response(kind: str) -> str:
    parts = _STATIC_RESPONSE_PROFILES.get(kind, ())
    return " ".join(part.strip() for part in parts if part.strip()).strip()


def build_help_response() -> str:
    capability_lines = "\n".join(f"- {item}" for item in _HELP_CAPABILITIES)
    example_lines = "\n".join(f"- {item}" for item in _HELP_EXAMPLES)
    return (
        "Saya bisa membantu dalam beberapa bentuk berikut:\n"
        f"{capability_lines}\n\n"
        "Contoh pertanyaan:\n"
        f"{example_lines}"
    )


def build_missing_surah_response(explicit_ayat: int) -> tuple[str, list[str]]:
    ayat_label = max(1, int(explicit_ayat))
    answer = (
        "Saya membutuhkan nama surah terlebih dahulu agar bisa menjelaskan ayat yang Anda maksud. "
        f"Silakan sebutkan nama surah untuk ayat {ayat_label} tersebut."
    )
    clarification_options = [
        f"Sebutkan nama surah untuk ayat {ayat_label}.",
        "Sebutkan apakah Anda ingin tafsir ringkas atau penjelasan tematik ayatnya.",
        "Jika ini lanjutan obrolan, lanjutkan pada sesi yang masih memuat surah sebelumnya.",
    ]
    return answer, clarification_options


def build_missing_context_response() -> tuple[str, list[str]]:
    answer = (
        "Saya membutuhkan konteks yang lebih spesifik agar jawaban tetap akurat. "
        "Silakan sebutkan surah, ayat, atau tema yang ingin dilanjutkan."
    )
    clarification_options = [
        "Sebutkan nama surah dan nomor ayat yang ingin dibahas.",
        "Sebutkan tema yang ingin dijelaskan, misalnya sabar, zakat, atau riba.",
        "Sebutkan apakah Anda ingin tafsir ringkas, ayat terkait, atau metadata ayat.",
    ]
    return answer, clarification_options


def build_system_identity_answer() -> str:
    return (
        "Qur'an RAG adalah asisten tanya jawab khusus Al-Qur'an yang adaptif, "
        "didukung oleh database Tafsir Kemenag RI dan teknologi pencarian semantik modern.\n\n"
        "Manfaat aplikasi ini dan keunggulan adaptif saya mencakup:\n"
        "- **Toleransi Typo**: Memahami pertanyaan meskipun ada kesalahan ketik (mis. 'sholat', 'ustadz', 'muhrim').\n"
        "- **Bahasa Awam**: Mengerti istilah populer seperti 'pacaran', 'pinjol', 'rejeki', 'toxic', atau 'healing' dan menghubungkannya ke konsep Al-Qur'an yang relevan.\n"
        "- **Konteks Cerdas**: Mendukung diskusi lanjutan (multi-turn) dengan mengingat topik sebelumnya tanpa mencampurnya dengan topik baru.\n"
        "- **Transparansi**: Memberikan rujukan ayat dan metadata (juz, halaman) secara akurat atau mengakui jika data tidak tersedia.\n\n"
        "Yang bisa saya bantu:\n"
        "- Menjelaskan tafsir ayat, kisah nabi (ibrah), dan tema-tema tematik (zakat, sabar, hukum, dll).\n"
        "- Memberikan rujukan ayat spesifik beserta metadata rincinya, termasuk jumlah surah dan kelengkapan lainnya.\n\n"
        "Batasan: Jawaban saya murni berbasis data teks yang tersedia; saya tidak memberikan fatwa pribadi atau menambahkan informasi di luar sumber rujukan."
    )


def build_surah_alias_metadata_answer(intent: QueryIntent, pertanyaan: str) -> str:
    surah_label = sanitize_runtime_text(intent.explicit_surah or "surah tersebut")
    normalized_query = normalize_query_text(pertanyaan)
    asks_reference = query_requests_verse_reference(normalized_query) or ("eksplisit" in normalized_query)
    if asks_reference:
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


def build_direct_surah_metadata_answer(intent: QueryIntent, pertanyaan: str) -> str:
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

    # Aggregation for surah metadata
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
    normalized = sanitize_runtime_text(text)
    if not normalized:
        return ""
    match = re.search(r"^(.+?[.!?])(?:\s|$)", normalized)
    sentence = match.group(1) if match else normalized
    return clip_text(sentence.strip(), 230)


def _normalize_sentence_start(text: str) -> str:
    value = (text or "").strip()
    if not value:
        return ""
    return value[0].lower() + value[1:] if len(value) > 1 else value.lower()


def build_grounded_answer_override(
    intent: QueryIntent,
    referensi: list[ReferensiItem] | None = None,
) -> str:
    # WHY: Dinonaktifkan (selalu kembalikan string kosong) agar jawaban hasil LLM
    # (yang natural dan utuh) tidak ditimpa/dioverride oleh teks template statik di akhir stream.
    return ""


def merge_answer_with_metadata_summary(
    answer_text: str,
    intent: QueryIntent,
    referensi: list[ReferensiItem] | None = None,
) -> str:
    # WHY: Dinonaktifkan (kembali ke answer asli) karena format metadata 
    # sekarang dileburkan secara lebih natural ke dalam respon LLM 
    # melalui llm_prompts agar UX lebih mengalir dan tidak robotik.
    return (answer_text or "").strip()


def build_follow_up(intent: QueryIntent, referensi: list[ReferensiItem] | None = None) -> str:
    # WHY: Dinonaktifkan (selalu string kosong). LLM diinstruksikan untuk memunculkan
    # pertanyaan follow-up secara luwes di dalam teks jawabannya sendiri sehingga 
    # Frontend tidak lagi menampilkan UI ikon/kotak follow_up bawaan yang kaku.
    return ""


def _extract_grounded_message_snippet(referensi: ReferensiItem) -> str:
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
        # Menghasilkan opsi klarifikasi dinamis berdasarkan query pengguna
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
