import re
from app.services.surah_utils import detect_surah_from_query


def _clip_text(text: str, max_chars: int) -> str:
    if not text:
        return ""
    return text if len(text) <= max_chars else text[:max_chars].rstrip() + "..."


def _clip_text_by_sentence(text: str, max_chars: int) -> str:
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


_FOLLOWUP_MARKER_PATTERN = re.compile(
    r"\b("
    r"lanjut(?:kan)?|jelaskan\s+(?:lagi|lanjut)|bahas(?:\s+lebih\s+(?:jauh|lanjut))?|"
    r"mendalami(?:\s+lebih\s+lanjut)?|dalami(?:\s+lebih\s+lanjut)?|lebih\s+jauh|"
    r"maksud(?:nya)?|yang\s+dimaksud|"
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
    # Persetujuan & Lanjutan Standar
    "ya", "iya", "yup", "yaps", "oke", "ok", "okei", "okey", "baik", "baiklah", 
    "mengerti", "paham", "ngerti", "sepakat", "setuju",
    # Perintah Melanjutkan (Chatbot style)
    "lanjut", "lanjutkan", "lanjutin", "lanjutt", "gas", "gass", "gassken", 
    "teruskan", "terusin", "next", "lagi", "terus", "coba lagi",
    # Meminta Penjelasan Ekstra
    "jelaskan lagi", "rincikan", "detailnya", "lebih detail", "contohnya", 
    "maksudnya", "artinya", "apa itu", "gimana", "gimana tuh", "terus gimana",
    # Sapaan Basa-Basi
    "sip", "siap", "siap min", "ok min", "oke bot", "mantap", "mantul", 
    "keren", "bagus", "makasih", "thanks", "nah", "nah iya", "betul"
}

_TOPIC_HINT_STOPWORDS = {
    # 1. Pronoun & Kata Ganti Orang
    "saya", "aku", "gue", "gw", "gua", "kamu", "anda", "lu", "loe", "kita", 
    "kami", "mereka", "dia", "beliau", "kalian", "nya", "ku", "mu",
    
    # 2. Kata Tanya (Question Words)
    "apa", "apakah", "siapa", "siapakah", "bagaimana", "bagaimanakah", "gimana", 
    "gmn", "mengapa", "kenapa", "knp", "dimana", "kapan", "berapa", "berapakah", 
    "mana", "seberapa",

    # 3. Kata Kerja Operasional (Prompting AI)
    "jelaskan", "lanjutkan", "lanjut", "ringkas", "ringkaskan", "sebutkan", 
    "carikan", "tunjukkan", "berikan", "kasih", "tahu", "buat", "bantu", "tolong", 
    "coba", "jelasin", "bacain", "tuliskan", "uraikan", "rincikan", "artikan", 
    "terjemahkan", "dalami", "bahas", "menceritakan", "mencari", "mengetahui",

    # 4. Preposisi & Konjungsi (Kata Sambung/Depan)
    "dalam", "pada", "di", "ke", "dari", "tentang", "mengenai", "terkait", 
    "perihal", "yang", "dan", "atau", "untuk", "buat", "dengan", "menurut", 
    "itu", "ini", "tersebut", "tadi", "nanti", "sebelumnya", "sesudahnya", 
    "lalu", "kemudian", "terus", "setelah", "sebelum", "kalau", "kalo", "jika", 
    "jikalau", "sebab", "karena", "karna", "krn", "agar", "supaya", "biar", 
    "walau", "walaupun", "meski", "meskipun", "namun", "tetapi", "tapi", 
    "sedangkan", "seperti", "bagaikan", "ibarat", "macam", "jenis", "yaitu", 
    "yakni", "adalah", "merupakan", "ialah",

    # 5. Keterangan Waktu, Sifat & Derajat
    "sekarang", "besok", "kemarin", "hari", "waktu", "saat", "ketika", "pas", 
    "pernah", "belum", "sudah", "lagi", "sedang", "akan", "lebih", "kurang", 
    "sangat", "paling", "agak", "cukup", "lumayan", "banyak", "sedikit", "semua", 
    "seluruh", "sebagian", "benar", "salah", "baik", "buruk", "baru", "lama",

    # 6. Partikel Chat, Slang & Basa-basi
    "dong", "deh", "sih", "lah", "kah", "pun", "aja", "saja", "tuh", "nih", 
    "kan", "kok", "yah", "loh", "lho", "emang", "emangnya", "oke", "ok", 
    "sip", "bro", "min", "bot", "ai", "chat", "gpt", "gemini",

    # 7. Kosakata Umum Agama (Bukan Topik Spesifik)
    "ayat", "surah", "surat", "quran", "alquran", "al", "tafsir", "terjemah", 
    "terjemahan", "makna", "arti", "maksud", "tema", "kisah", "hukum", "hikmah", 
    "pelajaran", "pesan", "moral", "dalil", "rujukan", "referensi", "kartu", 
    "pandangan", "islam", "agama", "detail", "praktis", "praktik", "penerapan"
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
    # Hindari menempelkan history untuk query pendek yang sebenarnya topik baru.
    # Query pendek tetap dianggap follow-up hanya bila memuat penunjuk konteks.
    if len(tokens) <= 2:
        return bool(_CONTEXT_DEPENDENT_PATTERN.search(normalized))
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


def extract_last_surah_mention(riwayat_percakapan, scan_items: int = 6) -> str:
    recent_items = list(riwayat_percakapan or [])[-scan_items:]
    for item in reversed(recent_items):
        konten = (getattr(item, "konten", "") or "").strip()
        if not konten:
            continue
        detected = detect_surah_from_query(konten)
        if detected:
            return detected

    last_reference = extract_last_reference(riwayat_percakapan, scan_items=scan_items)
    if ":" in last_reference:
        return last_reference.split(":", 1)[0].strip()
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
        pieces.append(f"pertanyaan sebelumnya: {_clip_text(last_user, max_item_chars)}")
    if last_ai:
        pieces.append(f"jawaban sebelumnya: {_clip_text(last_ai, max_item_chars)}")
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
        konten = _clip_text_by_sentence((getattr(item, "konten", "") or "").strip(), max_item_chars)
        if konten:
            line = f"{peran}: {konten}"
            projected = consumed_chars + len(line) + 1
            if projected > max_total_chars:
                remaining = max_total_chars - consumed_chars
                if remaining <= len(peran) + 3:
                    break
                clip_budget = max(0, remaining - len(peran) - 2)
                parts.append(f"{peran}: {_clip_text_by_sentence(konten, clip_budget)}")
                break
            parts.append(line)
            consumed_chars = projected
    return "\n".join(parts)


def extract_history_topic_keywords(
    riwayat_percakapan,
    *,
    max_items: int = 6,
    max_keywords: int = 4,
) -> list[str]:
    counts: dict[str, int] = {}
    for item in list(riwayat_percakapan or [])[-max_items:]:
        konten = (getattr(item, "konten", "") or "").strip().lower()
        if not konten:
            continue
        normalized = re.sub(r"[^\w\s:']", " ", konten)
        for token in normalized.split():
            clean = token.strip(": ").strip()
            if len(clean) < 4 or clean in _TOPIC_HINT_STOPWORDS:
                continue
            counts[clean] = counts.get(clean, 0) + 1

    ranked = sorted(
        counts.items(),
        key=lambda item: (-item[1], -len(item[0]), item[0]),
    )
    return [token for token, _ in ranked[: max(1, max_keywords)]]


def build_riwayat(
    riwayat_percakapan,
    history_turn_limit: int,
    max_history_item_chars: int,
    max_history_total_chars: int,
) -> str:
    recent_items = list(riwayat_percakapan or [])[-history_turn_limit:]
    parts: list[str] = []
    consumed_chars = 0

    for item in recent_items:
        peran = "Pengguna" if getattr(item, "peran", "") == "user" else "Asisten"
        konten = getattr(item, "konten", "")
        line = f"{peran}: {_clip_text_by_sentence(konten, max_history_item_chars)}"
        projected = consumed_chars + len(line) + 1
        if projected > max_history_total_chars:
            remaining = max_history_total_chars - consumed_chars
            if remaining <= 12:
                break
            prefix = f"{peran}: "
            budget = max(0, remaining - len(prefix))
            parts.append((prefix + _clip_text_by_sentence(konten, budget)).strip())
            break
        parts.append(line)
        consumed_chars = projected
    return "\n".join(parts)
