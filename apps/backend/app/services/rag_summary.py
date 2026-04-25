import re
from typing import Iterable

from app.services.rag_references import (
    extract_reference_keys_from_text,
    remove_unsupported_reference_mentions,
    validate_summary_claims_against_history,
)
from app.services.rag_text import clip_text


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
