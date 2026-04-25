import re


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
    cleaned = re.sub(r"(?m)^\s*[Ã¢â‚¬Â¢Ã¢â€”ÂÃ¢â€”Â¦Ã¢â€“Âª]\s*", "- ", cleaned)
    cleaned = re.sub(r"(?m)^\s*\*\s+", "- ", cleaned)
    cleaned = re.sub(r"(?m)^\s*(\d+)\)\s+", r"\1. ", cleaned)
    cleaned = re.sub(r"(?im)^\s*pesan\s+moral\s*[:\-]?\s*", "Pesan Moral: ", cleaned)
    # Hilangkan label pertanyaan lanjutan agar body jawaban tetap fokus pada fakta.
    cleaned = re.sub(
        r"\n?\s*pertanyaan\s+lanjutan\s*:\s*.*?(?=\n\n|\Z)",
        "",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    cleaned = re.sub(
        r"\n?\s*apakah\s+ada\s+.*\?\s*$",
        "",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if answer_mode in {"metadata", "identity"}:
        cleaned = re.sub(r"\n?\s*pesan\s+moral\s*:\s*.*?(?=\n\n|\Z)", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
        cleaned = re.sub(r"\n?\s*apakah\s+anda\s+ingin\s+saya\s+lanjutkan.*?(?=\n\n|\Z)", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
        cleaned = re.sub(r"(?i)\.?\s*informasi\s+ini\s+ditemukan\s+dalam\s+.*?(?=\n|$)", "", cleaned)
        cleaned = re.sub(r"\n{2,}", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()
