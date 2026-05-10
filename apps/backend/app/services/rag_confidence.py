from app.models.schemas import ReferensiItem
from app.services.query_intent import QueryIntent, QueryIntentKind

MID_CONFIDENCE_MESSAGE_PREFIX = (
    "Afwan (mohon maaf), saya menemukan indikasi ayat yang terkait, tetapi tingkat relevansinya belum cukup kuat "
    "untuk menyimpulkan jawaban secara pasti."
)


def _clip_text(text: str, max_chars: int) -> str:
    if not text:
        return ""
    return text if len(text) <= max_chars else text[:max_chars].rstrip() + "..."


def is_mid_confidence_score(
    score: float,
    threshold: float,
    margin: float,
    min_score: float,
) -> bool:
    if threshold <= 0.0:
        return False
    safe_margin = max(0.0, margin)
    floor = max(0.0, threshold - safe_margin)
    if threshold > min_score:
        floor = max(floor, min_score)
    floor = min(floor, threshold)
    return floor <= score < threshold


def should_offer_mid_confidence_response(intent: QueryIntent) -> bool:
    return intent.kind in {
        QueryIntentKind.ASK_TEMA,
        QueryIntentKind.ASK_KISAH,
        QueryIntentKind.ASK_TAFSIR_SURAH,
    }


def build_mid_confidence_message(
    pertanyaan: str,
    referensi: list[ReferensiItem],
    score: float,
    threshold: float,
) -> str:
    if not referensi:
        return (
            "Afwan (mohon maaf), saya belum menemukan rujukan ayat yang cukup relevan "
            "untuk menjawab pertanyaan ini secara aman."
        )
    lead = referensi[0]
    snippet = _clip_text(lead.terjemahan or "", 170)
    return (
        f"{MID_CONFIDENCE_MESSAGE_PREFIX}\n\n"
        f"Rujukan terdekat saat ini adalah Surah {lead.surah}:{lead.ayat}, "
        f"dengan cuplikan terjemahan: \"{snippet}\".\n\n"
        "Agar jawaban tetap akurat dan tidak bersifat asumsi, mohon perjelas fokus Anda "
        f"(misalnya aspek hukum, hikmah, atau penerapan praktis dari topik \"{_clip_text(pertanyaan, 90)}\")."
    )


def build_mid_confidence_follow_up(referensi: list[ReferensiItem]) -> str:
    if not referensi:
        return "Silakan perjelas maksud pertanyaan agar saya dapat mencari ayat yang lebih tepat."
    lead = referensi[0]
    return (
        f"Apakah Anda ingin saya fokus ke tafsir Surah {lead.surah}:{lead.ayat}, "
        "atau Anda ingin saya fokus ke tema yang lebih spesifik?"
    )


def _intent_focus_hint(intent: QueryIntent) -> str:
    if intent.kind == QueryIntentKind.ASK_KISAH:
        return "alur kisah, tokoh, atau hikmah spesifik"
    if intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH:
        return "tafsir ayat tertentu, bukan cakupan surah yang terlalu luas"
    if intent.kind == QueryIntentKind.ASK_QURAN_METADATA:
        return "field metadata spesifik (mis. juz, halaman, atau kategori surah)"
    return "fokus topik yang lebih spesifik (mis. hukum, hikmah, atau penerapan)"


def build_low_confidence_message(
    intent: QueryIntent,
    pertanyaan: str,
    referensi: list[ReferensiItem] | None,
    score: float,
    threshold: float,
) -> str:
    refs = referensi or []
    focus_hint = _intent_focus_hint(intent)

    # Hanya tampilkan referensi jika skor cukup dekat dengan threshold
    # untuk menghindari referensi yang misleading bagi pengguna
    show_reference = refs and score >= max(threshold - 0.08, 0.65)

    if show_reference:
        lead = refs[0]
        snippet = _clip_text(lead.terjemahan or lead.tafsir_wajiz or "", 150)
        return (
            "Afwan (mohon maaf), saya belum menemukan rujukan ayat yang cukup kuat "
            "untuk menjawab pertanyaan ini secara spesifik.\n\n"
            f"Rujukan terdekat: Surah {lead.surah}:{lead.ayat} "
            f"(\"{snippet}\").\n\n"
            f"Silakan coba perjelas {focus_hint} agar pencarian lebih tepat."
        )
    return (
        "Afwan (mohon maaf), saya belum menemukan rujukan ayat yang cukup relevan "
        "untuk menjawab pertanyaan ini.\n\n"
        f"Silakan coba perjelas {focus_hint}, atau gunakan kata kunci yang lebih spesifik "
        "terkait topik Al-Qur'an yang ingin Anda bahas."
    )
