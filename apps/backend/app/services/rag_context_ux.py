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
    explicit_surah = sanitize_runtime_text(intent.explicit_surah or "")

    # Prefer deterministic metadata completion when user explicitly requests
    # surah number + total ayat to avoid partial LLM answers.
    if explicit_surah and {"surah", "jumlah_ayat"}.issubset(requested):
        surah_number = resolve_surah_number(explicit_surah)
        total_ayat = resolve_total_ayat(explicit_surah)
        if surah_number is not None and total_ayat is not None:
            return (
                f"Surah {explicit_surah} adalah surah ke-{surah_number} "
                f"dan terdiri dari {total_ayat} ayat."
            )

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

    if "jumlah_ayat" in requested and explicit_surah:
        total_ayat = resolve_total_ayat(explicit_surah)
        if total_ayat is not None:
            return f"Surah {explicit_surah} terdiri dari {total_ayat} ayat."

    if "surah" in requested and explicit_surah:
        surah_number = resolve_surah_number(explicit_surah)
        if surah_number is not None:
            return f"Surah {explicit_surah} adalah surah ke-{surah_number}."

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
    refs = referensi or []
    if not refs:
        return ""

    if intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK:
        lead = refs[0]
        verse_summary = clip_text(sanitize_runtime_text(lead.terjemahan), 260)
        tafsir_sentence = _first_sentence(lead.tafsir_wajiz or lead.tafsir_tahlili)
        parts = [
            (
                f"Berdasarkan rujukan yang tersedia, Surah {lead.surah} ayat {lead.ayat} "
                f"menegaskan: {verse_summary}"
            ).strip()
        ]
        if tafsir_sentence:
            parts.append(
                "Tafsir ringkasnya menekankan bahwa "
                + _normalize_sentence_start(tafsir_sentence).rstrip(".")
                + "."
            )
        return "\n\n".join(part for part in parts if part).strip()

    if intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH and intent.explicit_ayat_range:
        allowed = set(intent.explicit_ayat_range)
        selected = [ref for ref in refs if ref.ayat in allowed]
        selected.sort(key=lambda ref: ref.ayat)
        if not selected:
            selected = refs[: min(3, len(refs))]
        lines = [
            "Berdasarkan rujukan yang tersedia, ringkasan tafsir ayat yang diminta adalah:"
        ]
        for ref in selected[: min(5, len(selected))]:
            snippet = _first_sentence(ref.tafsir_wajiz or ref.terjemahan)
            lines.append(f"- Surah {ref.surah}:{ref.ayat} - {snippet}")
        return "\n".join(lines).strip()

    return ""


def merge_answer_with_metadata_summary(
    answer_text: str,
    intent: QueryIntent,
    referensi: list[ReferensiItem] | None = None,
) -> str:
    answer = (answer_text or "").strip()
    if not answer:
        return answer

    metadata_summary = build_reference_metadata_summary(intent, referensi)
    if not metadata_summary:
        return answer

    normalized_answer = normalize_query_text(answer)
    normalized_summary = normalize_query_text(metadata_summary)
    if normalized_summary and normalized_summary in normalized_answer:
        return answer

    return f"{metadata_summary}\n\n{answer}"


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
