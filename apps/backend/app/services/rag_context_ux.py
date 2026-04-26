import re

from app.models.schemas import ReferensiItem
from app.services.query_intent import QueryIntent, QueryIntentKind, normalize_query_text
from app.services.rag_context_policy import query_requests_verse_reference
from app.services.rag_text import clip_text
from app.services.surah_utils import resolve_surah_number, resolve_total_ayat, sanitize_runtime_text


def build_system_identity_answer() -> str:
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

    if "kategori_surah" in requested and intent.explicit_surah:
        return (
            f"Saya belum menemukan metadata kategori surah yang cukup jelas untuk Surah {intent.explicit_surah}."
        )

    if "jumlah_ayat" in requested and intent.explicit_surah:
        total_ayat = resolve_total_ayat(intent.explicit_surah)
        if total_ayat is not None:
            return f"Surah {intent.explicit_surah} terdiri dari {total_ayat} ayat."

    if "surah" in requested and intent.explicit_surah:
        surah_number = resolve_surah_number(intent.explicit_surah)
        if surah_number is not None:
            return f"Surah {intent.explicit_surah} adalah surah ke-{surah_number}."

    if "ayat" in requested and "ayat tentang" in normalized_query:
        return ""

    return ""


def build_follow_up(intent: QueryIntent, referensi: list[ReferensiItem] | None = None) -> str:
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
        return [
            "Perjelas fokus hukum yang ingin dibahas.",
            "Perjelas fokus hikmah dari ayat yang dimaksud.",
            "Perjelas fokus penerapan praktis yang Anda inginkan.",
        ]

    lead = refs[0]
    label = f"{lead.surah}:{lead.ayat}"
    if intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK:
        return [
            f"Fokus tafsir ringkas dari {label}.",
            f"Fokus kaitan {label} dengan ayat tema terkait.",
            f"Fokus penerapan nilai utama dari {label} dalam kondisi saat ini.",
        ]
    if intent.kind == QueryIntentKind.ASK_KISAH:
        return [
            f"Fokus urutan peristiwa utama pada rujukan {label}.",
            f"Fokus hikmah/ibrah yang paling menonjol dari {label}.",
            "Fokus penerapan pelajaran kisah pada kondisi saat ini.",
        ]
    if intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH:
        return [
            "Fokus perbandingan poin utama antar ayat rujukan.",
            "Fokus hikmah utama yang paling relevan untuk pengguna.",
            "Fokus penerapan praktis berdasarkan tafsir rujukan.",
        ]
    return [
        f"Fokus hukum inti berdasarkan rujukan {label}.",
        f"Fokus hikmah utama dari rujukan {label}.",
        "Fokus penerapan praktis yang paling relevan saat ini.",
    ]
