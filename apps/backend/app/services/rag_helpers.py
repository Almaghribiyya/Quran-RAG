import re
from dataclasses import dataclass
from typing import Iterable

from app.models.schemas import ReferensiItem
from app.services.query_intent import QueryIntent, QueryIntentKind, normalize_query_text
from app.services.surah_utils import detect_surah_from_query, sanitize_runtime_text


NO_DATA_MESSAGE = "Sistem belum memiliki data ayat yang cukup untuk menjawab pertanyaan ini."
LOW_RELEVANCE_MESSAGE = (
    "Afwan (mohon maaf), saya adalah asisten yang dirancang khusus untuk membahas topik terkait Al-Qur'an. "
    "Pertanyaan Anda tampaknya berada di luar domain pengetahuan saya atau saya belum menemukan "
    "rujukan ayat yang cukup relevan. Silakan coba kata kunci lain yang lebih mendasar."
)
SESSION_BUDGET_EXCEEDED_MESSAGE = (
    "Percakapan pada sesi ini telah mencapai batas kapasitas. "
    "Silakan mulai sesi obrolan baru."
)


@dataclass(frozen=True)
class ContextLimits:
    max_arabic_chars: int
    max_transliteration_chars: int
    max_terjemahan_chars: int
    max_tafsir_wajiz_chars: int
    max_tafsir_tahlili_chars: int
    max_tafsir_tahlili_compact_chars: int
    max_context_total_chars: int


def query_kind_label(intent: QueryIntent) -> str:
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
    return mapping.get(intent.kind, "query tematik")


def resolve_top_k(intent: QueryIntent, requested_top_k: int) -> int:
    safe_top_k = max(1, min(requested_top_k, 5))
    if intent.kind in {QueryIntentKind.ASK_SYSTEM_IDENTITY, QueryIntentKind.ASK_AYAT_SPESIFIK}:
        return 1
    if intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH:
        if len(intent.explicit_surahs) >= 2:
            return max(safe_top_k, 8 if intent.full_scope_requested else 4)
        return max(safe_top_k, 3)
    if intent.kind in {
        QueryIntentKind.ASK_SURAH_METADATA,
        QueryIntentKind.ASK_ENTITY_ALIAS,
        QueryIntentKind.ASK_QURAN_METADATA,
    }:
        return max(safe_top_k, 3)
    return min(safe_top_k, 3)


def query_requests_verse_reference(normalized_query: str) -> bool:
    return bool(
        re.search(
            r"\b(ayat|rujukan|dalil|surah\s+berapa|surat\s+berapa|teks\s+arab)\b",
            normalized_query,
        )
    )


def resolve_user_reference_limit(intent: QueryIntent, pertanyaan: str) -> int:
    normalized = normalize_query_text(pertanyaan)
    if intent.kind in {QueryIntentKind.ASK_CONVERSATION_SUMMARY, QueryIntentKind.ASK_SYSTEM_IDENTITY}:
        return 0

    metadata_intents = {
        QueryIntentKind.ASK_SURAH_METADATA,
        QueryIntentKind.ASK_ENTITY_ALIAS,
        QueryIntentKind.ASK_QURAN_METADATA,
    }
    if intent.kind in metadata_intents and not query_requests_verse_reference(normalized):
        return 0
    if intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK:
        return 1
    if intent.kind in {QueryIntentKind.ASK_TAFSIR_SURAH, QueryIntentKind.ASK_KISAH}:
        return 3
    return 3


def is_refusal_answer(answer_text: str) -> bool:
    normalized = normalize_query_text(answer_text)
    refusal_markers = (
        "di luar domain",
        "belum menemukan penjelasan spesifik",
        "belum memiliki data ayat",
        "silakan coba kata kunci lain",
    )
    return any(marker in normalized for marker in refusal_markers)


def normalize_reference_surah_key(surah_name: str) -> str:
    return normalize_query_text(surah_name).replace("'", "").strip()


def extract_reference_keys_from_text(text: str) -> set[str]:
    if not text:
        return set()
    normalized_text = normalize_query_text(text)
    keys: set[str] = set()
    patterns = (
        r"\bsurah\s+([a-z][a-z']*(?:[\-\s][a-z][a-z']*){0,4})\s+ayat\s+(\d{1,3})\b",
        r"\bsurah\s+([a-z][a-z']*(?:[\-\s][a-z][a-z']*){0,4})\s+(\d{1,3})\b",
        r"\bsurah\s+([a-z][a-z']*(?:[\-\s][a-z][a-z']*){0,4})\s+\d{1,3}\s*:\s*(\d{1,3})\b",
        r"\b([a-z][a-z']*(?:[\-\s][a-z][a-z']*){0,4})\s+ayat\s+(\d{1,3})\b",
        r"\b([a-z][a-z']*(?:[\-\s][a-z][a-z']*){0,4})\s+\d{1,3}\s*:\s*(\d{1,3})\b",
        r"\b([a-z][a-z']*(?:[\-\s][a-z][a-z']*){0,3})\s*:\s*(\d{1,3})\b",
    )
    for pattern in patterns:
        for surah_name, ayat in re.findall(pattern, normalized_text):
            canonical_surah = detect_surah_from_query(surah_name)
            if canonical_surah:
                keys.add(f"{normalize_reference_surah_key(canonical_surah)}:{ayat}")
    return keys


def answer_mentions_reference(answer_text: str, ref: ReferensiItem) -> bool:
    mentioned = extract_reference_keys_from_text(answer_text or "")
    ref_key = f"{normalize_reference_surah_key(ref.surah)}:{ref.ayat}"
    return ref_key in mentioned


def extract_allowed_history_reference_keys(riwayat_percakapan) -> set[str]:
    allowed: set[str] = set()
    for item in riwayat_percakapan or []:
        konten = (getattr(item, "konten", "") or "").strip()
        if konten:
            allowed.update(extract_reference_keys_from_text(konten))
    return allowed


def remove_unsupported_reference_mentions(text: str, unsupported: set[str]) -> str:
    if not text or not unsupported:
        return text

    cleaned = text
    for key in unsupported:
        surah_key, ayat = key.split(":", 1)
        surah_pattern = re.escape(surah_key).replace(r"\ ", r"\\s+")
        patterns = (
            rf"\b{surah_pattern}\s*:\s*{re.escape(ayat)}\b",
            rf"\bsurah\s+{surah_pattern}\s+ayat\s+{re.escape(ayat)}\b",
            rf"\b(?:surah\s+)?{surah_pattern}\s*\(\s*\d{{1,3}}\s*:\s*{re.escape(ayat)}\s*\)\b",
            rf"\b(?:surah\s+)?{surah_pattern}\s+\d{{1,3}}\s*:\s*{re.escape(ayat)}\b",
            rf"\b(?:surah\s+)?{surah_pattern}\s+{re.escape(ayat)}\b",
        )
        for pattern in patterns:
            cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)

    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def validate_summary_claims_against_history(summary_text: str, riwayat_percakapan) -> str:
    mentioned = extract_reference_keys_from_text(summary_text)
    if not mentioned:
        return summary_text
    allowed = extract_allowed_history_reference_keys(riwayat_percakapan)
    unsupported = {key for key in mentioned if key not in allowed}
    return remove_unsupported_reference_mentions(summary_text, unsupported)


def strip_reference_mentions_for_summary(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"(?is)\*\*?\s*rujukan\s+ayat\s*:.*$", "", text)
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
    mentioned_refs = extract_reference_keys_from_text(cleaned)
    cleaned = remove_unsupported_reference_mentions(cleaned, mentioned_refs)
    cleaned = re.sub(r"\b(dalam|pada|tentang|mengenai)\s*(?=[.,;:!?]|$)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\(\s*\)", "", cleaned)
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{2,}", "\n", cleaned)
    return cleaned.strip(" \n-:")


def clip_text(text: str, max_chars: int) -> str:
    if not text:
        return ""
    return text if len(text) <= max_chars else text[:max_chars].rstrip() + "..."


def clip_text_by_sentence(text: str, max_chars: int) -> str:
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
        return " ".join(clipped).strip()
    return text[:max_chars].rstrip() + "..."


def build_history_only_summary(riwayat_percakapan, history_turn_limit: int) -> str:
    if not riwayat_percakapan:
        return "Belum ada riwayat percakapan yang bisa diringkas."

    recent_items = list(riwayat_percakapan)[-history_turn_limit:]
    user_messages: list[str] = []
    ai_messages: list[str] = []
    for item in recent_items:
        konten = strip_reference_mentions_for_summary((getattr(item, "konten", "") or "").strip())
        if not konten:
            continue
        peran = (getattr(item, "peran", "") or "").lower().strip()
        if peran == "user":
            user_messages.append(clip_text(konten, 140))
        elif peran == "ai":
            ai_messages.append(clip_text(konten, 180))

    lines = ["Ringkasan percakapan saat ini:"]
    if user_messages[-3:]:
        lines.append("- Topik yang ditanyakan pengguna: " + " | ".join(user_messages[-3:]))
    if ai_messages[-2:]:
        lines.append("- Inti jawaban yang sudah diberikan: " + " | ".join(ai_messages[-2:]))
    lines.append("Silakan pilih satu poin jika Anda ingin saya lanjutkan pembahasan lebih mendalam.")
    return validate_summary_claims_against_history("\n".join(lines), riwayat_percakapan)


def iter_summary_tokens(summary_text: str) -> Iterable[str]:
    for chunk in re.findall(r"\S+\s*", summary_text):
        yield chunk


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


def select_user_references(intent: QueryIntent, pertanyaan: str, referensi: list[ReferensiItem]) -> list[ReferensiItem]:
    if not referensi:
        return []
    ref_limit = resolve_user_reference_limit(intent, pertanyaan)
    return referensi[:ref_limit] if ref_limit > 0 else []


def build_reference_signature(referensi: list[ReferensiItem]) -> str:
    return "|".join(f"{r.surah}:{r.ayat}" for r in referensi)


_FOLLOWUP_MARKER_PATTERN = re.compile(
    r"\b("
    r"lanjut(?:kan)?|jelaskan(?:\s+lagi|\s+lanjut)?|maksud(?:nya)?|yang\s+dimaksud|"
    r"ayat(?:nya|\s+tersebut)?|surah(?:nya|\s+tersebut)?|tema(?:nya|\s+ini)?|"
    r"topik(?:nya|\s+ini)?|bahasan(?:nya|\s+ini)?|pembahasan(?:nya|\s+ini)?|"
    r"penjelasan\s+lanjut|uraikan\s+lebih\s+lanjut|rincikan|perjelas|detail(?:nya)?"
    r")\b"
)
_CONTEXT_DEPENDENT_PATTERN = re.compile(
    r"\b("
    r"ini|itu|tersebut|tadi|barusan|yang\s+tadi|yang\s+itu|hal\s+ini|hal\s+tersebut|"
    r"contoh(?:nya)?|penerapan(?:nya)?|praktik(?:nya)?|dampak(?:nya)?|hikmah(?:nya)?|"
    r"bagaimana\s+penerapan(?:nya)?|bagaimana\s+praktik(?:nya)?"
    r")\b"
)
_SHORT_ACK_FOLLOWUPS = {
    "ya",
    "iya",
    "yup",
    "oke",
    "ok",
    "baik",
    "lanjut",
    "lanjutkan",
    "jelaskan",
    "jelaskan lagi",
    "rincikan",
}


def looks_like_followup_query(normalized_query: str) -> bool:
    normalized = (normalized_query or "").strip()
    tokens = [token for token in normalized.split() if token]
    if not tokens:
        return False
    if re.match(r"^(?:apa|siapa)\s+itu\s+[a-z0-9']+(?:\s+[a-z0-9']+)?$", normalized):
        return False
    if normalized in _SHORT_ACK_FOLLOWUPS:
        return True
    if len(tokens) <= 3 and any(
        marker in normalized
        for marker in (
            "lanjut",
            "maksud",
            "jelas",
            "rinc",
            "tersebut",
            "ayatnya",
            "surahnya",
            "topiknya",
            "bahasannya",
            "konteksnya",
            "contohnya",
            "penerapannya",
            "praktiknya",
            "dampaknya",
        )
    ):
        return True
    if _FOLLOWUP_MARKER_PATTERN.search(normalized):
        return True
    return bool(len(tokens) <= 8 and _CONTEXT_DEPENDENT_PATTERN.search(normalized))


def should_use_history_for_query(normalized_query: str) -> bool:
    normalized = (normalized_query or "").strip()
    if not normalized:
        return False
    if looks_like_followup_query(normalized):
        return True

    tokens = [token for token in normalized.split() if token]
    if len(tokens) <= 2:
        return True
    if len(tokens) <= 8 and _CONTEXT_DEPENDENT_PATTERN.search(normalized):
        return True
    return False


def extract_last_reference(riwayat_percakapan, scan_items: int = 6) -> str:
    pattern = re.compile(r"\b([A-Za-z][A-Za-z'\-\s]+):\s*(\d{1,3})\b")
    for item in reversed(list(riwayat_percakapan or [])[-scan_items:]):
        konten = (getattr(item, "konten", "") or "").strip()
        matches = pattern.findall(konten)
        if matches:
            surah, ayat = matches[-1]
            return f"{surah.strip()}:{ayat}"
    return ""


def build_history_anchor(
    riwayat_percakapan,
    max_items: int = 6,
    max_item_chars: int = 220,
) -> str:
    recent_items = list(riwayat_percakapan or [])[-max_items:]
    last_user = ""
    last_ai = ""
    for item in reversed(recent_items):
        konten = (getattr(item, "konten", "") or "").strip()
        peran = (getattr(item, "peran", "") or "").lower().strip()
        if konten and not last_ai and peran == "ai":
            last_ai = konten
        if konten and not last_user and peran == "user":
            last_user = konten
        if last_user and last_ai:
            break

    pieces: list[str] = []
    if last_user:
        pieces.append(f"pertanyaan sebelumnya: {clip_text(last_user, max_item_chars)}")
    if last_ai:
        pieces.append(f"jawaban sebelumnya: {clip_text(last_ai, max_item_chars)}")
    last_reference = extract_last_reference(riwayat_percakapan, scan_items=max_items)
    if last_reference:
        pieces.append(f"rujukan terakhir: {last_reference}")
    return " | ".join(pieces)


def build_recent_history_window(
    riwayat_percakapan,
    max_items: int = 8,
    max_item_chars: int = 320,
    max_total_chars: int = 2800,
) -> str:
    if max_total_chars <= 0:
        return ""
    parts: list[str] = []
    consumed_chars = 0
    for item in list(riwayat_percakapan or [])[-max_items:]:
        peran = "Pengguna" if (getattr(item, "peran", "") or "").lower().strip() == "user" else "Asisten"
        konten = clip_text((getattr(item, "konten", "") or "").strip(), max_item_chars)
        if konten:
            line = f"{peran}: {konten}"
            projected = consumed_chars + len(line) + 1
            if projected > max_total_chars:
                remaining = max_total_chars - consumed_chars
                if remaining <= len(peran) + 3:
                    break
                clip_budget = max(0, remaining - len(peran) - 2)
                parts.append(f"{peran}: {clip_text(konten, clip_budget)}")
                break
            parts.append(line)
            consumed_chars = projected
    return "\n".join(parts)


def prioritize_history_references_for_followup(chunks, intent: QueryIntent, riwayat_percakapan):
    if not chunks or not riwayat_percakapan:
        return chunks
    if intent.explicit_surah or intent.explicit_ayat is not None:
        return chunks
    if not should_use_history_for_query(intent.normalized_query):
        return chunks

    allowed_keys = extract_allowed_history_reference_keys(riwayat_percakapan)
    if not allowed_keys:
        return chunks
    prioritized = [
        chunk for chunk in chunks
        if f"{normalize_reference_surah_key(chunk.nama_surah)}:{chunk.ayat}" in allowed_keys
    ]
    return prioritized or chunks


def deduplicate_chunks(raw_chunks):
    seen = set()
    unique = []
    for chunk in raw_chunks:
        key = f"{chunk.surah}-{chunk.ayat}"
        if key not in seen:
            seen.add(key)
            unique.append(chunk)
    return unique


def filter_chunks_by_intent(chunks, intent: QueryIntent):
    filtered = chunks
    if intent.explicit_surah:
        allowed_surahs = set(intent.explicit_surahs or [intent.explicit_surah])
        filtered = [c for c in filtered if c.nama_surah in allowed_surahs]
    if intent.explicit_ayat is not None:
        filtered = [c for c in filtered if c.ayat == intent.explicit_ayat]
    return filtered


def balance_multi_surah_chunks(chunks, intent: QueryIntent, top_k: int):
    if len(intent.explicit_surahs) < 2:
        return chunks[:top_k]

    grouped = {name: [] for name in intent.explicit_surahs}
    for chunk in chunks:
        if chunk.nama_surah in grouped:
            grouped[chunk.nama_surah].append(chunk)
    for bucket in grouped.values():
        bucket.sort(key=lambda item: item.score, reverse=True)

    selected = []
    used = set()
    max_rounds = max((len(bucket) for bucket in grouped.values()), default=0)
    for idx in range(max_rounds):
        if len(selected) >= top_k:
            break
        for surah_name in intent.explicit_surahs:
            if len(selected) >= top_k:
                break
            bucket = grouped.get(surah_name, [])
            if idx >= len(bucket):
                continue
            candidate = bucket[idx]
            key = f"{candidate.nama_surah}:{candidate.ayat}"
            if key not in used:
                used.add(key)
                selected.append(candidate)

    if len(selected) < top_k:
        remaining = [chunk for chunk in chunks if f"{chunk.nama_surah}:{chunk.ayat}" not in used]
        remaining.sort(key=lambda item: item.score, reverse=True)
        for chunk in remaining:
            if len(selected) >= top_k:
                break
            selected.append(chunk)
    return selected[:top_k]


def align_answer_citations(jawaban: str, referensi: list[ReferensiItem], intent: QueryIntent) -> str:
    if not referensi:
        return jawaban
    allowed = [f"{ref.surah}:{ref.ayat}" for ref in referensi if answer_mentions_reference(jawaban, ref)]
    if intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK and allowed:
        allowed = allowed[:1]
    elif not allowed:
        allowed = [f"{referensi[0].surah}:{referensi[0].ayat}"]

    footer = "\n\n**Rujukan ayat:**\n" + "\n".join(f"- {ref}" for ref in allowed)
    if "rujukan ayat" not in jawaban.lower():
        return jawaban.rstrip() + footer

    marker = re.search(
        r"(?:^|\n)\s*(?:\*\*\s*)?rujukan\s+ayat\s*:\s*(?:\*\*)?\s*(?:\n|$)",
        jawaban,
        flags=re.IGNORECASE,
    )
    if marker:
        return jawaban[: marker.start()].rstrip() + footer
    return jawaban.rstrip() + footer


def select_answer_aligned_references(jawaban: str, referensi: list[ReferensiItem], intent: QueryIntent) -> list[ReferensiItem]:
    if not referensi:
        return []
    matched = [ref for ref in referensi if answer_mentions_reference(jawaban, ref)]
    if intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK:
        return (matched or referensi)[:1]
    return matched or referensi[:1]


def sanitize_llm_output(text: str) -> str:
    if not text:
        return ""
    sanitized = re.sub(r"<think\b[^>]*>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL)
    sanitized = re.sub(r"<think\b[^>]*>.*$", "", sanitized, flags=re.IGNORECASE | re.DOTALL)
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


def postprocess_answer_by_mode(jawaban: str, answer_mode: str) -> str:
    if not jawaban:
        return ""
    cleaned = jawaban.replace("\r\n", "\n")
    cleaned = "\n".join(line.rstrip() for line in cleaned.split("\n"))
    cleaned = re.sub(r"(?m)^\s*[â€¢â—â—¦â–ª]\s*", "- ", cleaned)
    cleaned = re.sub(r"(?m)^\s*\*\s+", "- ", cleaned)
    cleaned = re.sub(r"(?m)^\s*(\d+)\)\s+", r"\1. ", cleaned)
    cleaned = re.sub(r"(?im)^\s*pesan\s+moral\s*[:\-]?\s*", "Pesan Moral: ", cleaned)
    if answer_mode in {"metadata", "identity"}:
        cleaned = re.sub(r"\n?\s*pesan\s+moral\s*:\s*.*?(?=\n\n|\Z)", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
        cleaned = re.sub(r"\n?\s*apakah\s+anda\s+ingin\s+saya\s+lanjutkan.*?(?=\n\n|\Z)", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
        cleaned = re.sub(r"(?i)\.?\s*informasi\s+ini\s+ditemukan\s+dalam\s+.*?(?=\n|$)", "", cleaned)
        cleaned = re.sub(r"\n{2,}", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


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


def detect_answer_mode(intent: QueryIntent, pertanyaan: str) -> str:
    normalized = normalize_query_text(pertanyaan)
    if intent.kind == QueryIntentKind.ASK_CONVERSATION_SUMMARY:
        return "conversation_summary"
    if intent.kind == QueryIntentKind.ASK_SYSTEM_IDENTITY:
        return "identity"
    if intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH and len(intent.explicit_surahs) >= 2:
        return "multi_surah"
    if intent.kind in {QueryIntentKind.ASK_SURAH_METADATA, QueryIntentKind.ASK_ENTITY_ALIAS, QueryIntentKind.ASK_QURAN_METADATA}:
        return "metadata"
    if "tafsir" in normalized or intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH:
        return "tafsir"
    if intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK:
        return "ayat"
    return "tematik"


def build_referensi(chunks) -> list[ReferensiItem]:
    return [
        ReferensiItem(
            skor_kemiripan=round(c.score, 4),
            surah=c.nama_surah,
            ayat=c.ayat,
            teks_arab=c.teks_arab,
            terjemahan=c.terjemahan,
            transliterasi=c.transliterasi,
            tafsir_wajiz=c.tafsir_wajiz,
            tafsir_tahlili=c.tafsir_tahlili,
        )
        for c in chunks
    ]


def _build_chunk_block(chunk, compact: bool, limits: ContextLimits) -> str:
    if compact:
        return (
            f"Surah {chunk.nama_surah}:{chunk.ayat}\n"
            f"Arab: {clip_text(chunk.teks_arab, limits.max_arabic_chars)}\n"
            f"Terjemahan: {clip_text(chunk.terjemahan, limits.max_terjemahan_chars)}\n"
            f"Tafsir Wajiz: {clip_text(chunk.tafsir_wajiz, limits.max_tafsir_wajiz_chars)}\n"
            f"Tafsir Tahlili (dipadatkan): {clip_text(chunk.tafsir_tahlili, limits.max_tafsir_tahlili_compact_chars)}"
        )
    return (
        f"Surah {chunk.nama_surah}:{chunk.ayat}\n"
        f"Arab: {clip_text(chunk.teks_arab, limits.max_arabic_chars)}\n"
        f"Transliterasi: {clip_text(chunk.transliterasi, limits.max_transliteration_chars)}\n"
        f"Terjemahan: {clip_text(chunk.terjemahan, limits.max_terjemahan_chars)}\n"
        f"Tafsir Wajiz: {clip_text(chunk.tafsir_wajiz, limits.max_tafsir_wajiz_chars)}\n"
        f"Tafsir Tahlili: {clip_text(chunk.tafsir_tahlili, limits.max_tafsir_tahlili_chars)}"
    )


def build_context(chunks, limits: ContextLimits) -> str:
    context = "\n\n".join(_build_chunk_block(chunk, compact=False, limits=limits) for chunk in chunks)
    if len(context) <= limits.max_context_total_chars:
        return context

    compact_context = "\n\n".join(_build_chunk_block(chunk, compact=True, limits=limits) for chunk in chunks)
    if len(compact_context) <= limits.max_context_total_chars:
        return compact_context
    return compact_context[: limits.max_context_total_chars].rstrip() + "..."


def build_riwayat(riwayat_percakapan, history_turn_limit: int, max_history_item_chars: int, max_history_total_chars: int) -> str:
    recent_items = list(riwayat_percakapan or [])[-history_turn_limit:]
    parts: list[str] = []
    consumed_chars = 0

    for item in recent_items:
        peran = "Pengguna" if getattr(item, "peran", "") == "user" else "Asisten"
        konten = getattr(item, "konten", "")
        line = f"{peran}: {clip_text_by_sentence(konten, max_history_item_chars)}"
        projected = consumed_chars + len(line) + 1
        if projected > max_history_total_chars:
            remaining = max_history_total_chars - consumed_chars
            if remaining <= 12:
                break
            prefix = f"{peran}: "
            budget = max(0, remaining - len(prefix))
            parts.append((prefix + clip_text_by_sentence(konten, budget)).strip())
            break
        parts.append(line)
        consumed_chars = projected
    return "\n".join(parts)
