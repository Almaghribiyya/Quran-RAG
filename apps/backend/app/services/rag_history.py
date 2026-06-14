"""
Why: File ini mengelola sinkronisasi memori sesi obrolan (Session History Context Window) guna mendeteksi serta menyusun teks riwayat percakapan secara asinkron.
Kegunaan & Manfaat: Menyediakan fungsi klasifikasi kueri lanjutan (follow-up query identification), ekstraksi entitas rujukan terakhir, serta teknik sliding window berbasis kalimat untuk menjaga konsumsi memori context window LLM tetap stabil di bawah ambang batas karakter (max_total_chars). File ini menjamin kelangsungan obrolan multi-turn bertema Al-Qur'an berjalan secara koheren tanpa kehilangan jangkar referensi (anchor context).

Referensi & Dependensi:
- Sliding Window Context Management: https://python.langchain.com/docs/concepts/chat_history/
- Information Retrieval Conversation History: `app.services.surah_utils.detect_surah_from_query`
- Regular Expressions (re compilation optimization): Python `re` Module
"""

import re
from app.services.surah_utils import detect_surah_from_query


def _clip_text(text: str, max_chars: int) -> str:
    """
    Memotong teks panjang secara paksa berdasarkan jumlah karakter maksimum dan memberikan akhiran elipsis (...).
    Tujuan: Digunakan secara internal sebagai pemotong string dasar cepat pada teks non-kalimat atau fragmen kata.
    """
    if not text:
        return ""
    return text if len(text) <= max_chars else text[:max_chars].rstrip() + "..."


def _clip_text_by_sentence(text: str, max_chars: int) -> str:
    """
    Memotong teks panjang dengan menjaga batas akhir kalimat (sentence boundary truncation) agar struktur teks tidak terputus di tengah kata.
    Tujuan: Memastikan pemotongan teks riwayat percakapan tetap bernilai natural dan tidak merusak makna kognitif pesan sebelum dikirim ke LLM.
    """
    if not text:
        return ""
    text = text.strip()
    if len(text) <= max_chars:
        return text

    # Memecah teks menjadi daftar kalimat berdasarkan tanda baca titik, tanya, atau seru
    sentences = re.split(r"(?<=[.!?])\s+", text)
    clipped: list[str] = []
    current_length = 0
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        # Kalkulasi proyeksi penambahan panjang karakter baru termasuk spasi pemisah
        projected = current_length + len(sentence) + (1 if clipped else 0)
        if projected > max_chars:
            break
        clipped.append(sentence)
        current_length = projected
    if clipped:
        return " ".join(clipped).strip()
    return text[:max_chars].rstrip() + "..."


# Pola ekspresi reguler kompilasi untuk mendeteksi penanda linguistik kueri lanjutan (follow-up request markers)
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

# Pola ekspresi reguler kompilasi untuk menangkap kata tunjuk atau frasa ketergantungan konteks (deictic expressions)
_CONTEXT_DEPENDENT_PATTERN = re.compile(
    r"\b("
    r"ini|itu|tersebut|tadi|barusan|yang\s+tadi|yang\s+itu|hal\s+ini|hal\s+tersebut|"
    r"contoh(?:nya)?|penerapan(?:nya)?|praktik(?:nya)?|dampak(?:nya)?|hikmah(?:nya)?|"
    r"bagaimana\s+penerapan(?:nya)?|bagaimana\s+praktik(?:nya)?"
    r")\b"
)

# Kumpulan kata balasan pendek (short acknowledgment) penanda konfirmasi atau instruksi teruskan obrolan chat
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

# Daftar kata henti komprehensif (RAG History Topic Stopwords) untuk memisahkan noise saat mencari kata kunci topik inti riwayat obrolan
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
    """
    Mengevaluasi secara heuristik apakah kueri teks yang masuk merupakan kueri lanjutan (follow-up) dari konteks percakapan sebelumnya.
    Tujuan: Menghindari pemrosesan kueri mandiri (standalone) yang dikira kueri bersambung dengan memeriksa kecocokan kata konfirmasi, pola regex penanda, dan batasan ukuran token.
    """
    normalized = (normalized_query or "").strip()
    tokens = [token for token in normalized.split() if token]
    if not tokens:
        return False
    # Pengecualian fail-fast jika kueri berupa pendefinisian entitas baru "Apa itu X" / "Siapa itu Y"
    if re.match(r"^(?:apa|siapa)\s+itu\s+[a-z0-9']+(?:\s+[a-z0-9']+)?$", normalized):
        return False
    if normalized in _SHORT_ACK_FOLLOWUPS:
        return True
    if len(tokens) <= 3 and any(
        marker in normalized
        for marker in (
            "lanjut","maksud","jelas","rinc","tersebut","ayatnya","surahnya","topiknya","bahasannya","konteksnya","contohnya","penerapannya","praktiknya","dampaknya",
        )
    ):
        return True
    if _FOLLOWUP_MARKER_PATTERN.search(normalized):
        return True
    return bool(len(tokens) <= 8 and _CONTEXT_DEPENDENT_PATTERN.search(normalized))


def should_use_history_for_query(normalized_query: str) -> bool:
    """
    Menetapkan kebijakan keputusan (decision policy) apakah memori riwayat sesi harus dilekatkan ke kueri saat ini atau dibersihkan (clear memory focus).
    Tujuan: Menghemat ruang token prompt dengan menolak pelekatan history jika kueri pendek di bawah 2 kata tidak mengandung kata tunjuk deiktik operasional.
    """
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
    """
    Melakukan pemindaian mundur (reverse scan) pada riwayat pesan terakhir untuk mendeteksi notasi sitasi ayat formal (format Surah_Name:Nomor_Ayat).
    Tujuan: Menemukan koordinat ayat terakhir yang sukses disajikan oleh AI sebagai jangkar referensi kueri ambigu hilir.
    """
    pattern = re.compile(r"\b([A-Za-z][A-Za-z'\-\s]+):\s*(\d{1,3})\b")
    for item in reversed(list(riwayat_percakapan or [])[-scan_items:]):
        konten = (getattr(item, "konten", "") or "").strip()
        matches = pattern.findall(konten)
        if matches:
            surah, ayat = matches[-1]
            return f"{surah.strip()}:{ayat}"
    return ""


def extract_last_surah_mention(riwayat_percakapan, scan_items: int = 6) -> str:
    """
    Mengekstrak nama entitas surah yang paling akhir disebutkan atau dibahas dalam jendela riwayat interaksi obrolan.
    Tujuan: Menyediakan fallback resolusi nama surah jika pengguna mengirimkan kueri lanjutan yang hanya menyebutkan nomor ayat saja.
    """
    recent_items = list(riwayat_percakapan or [])[-scan_items:]
    for item in reversed(recent_items):
        konten = (getattr(item, "konten", "") or "").strip()
        if not konten:
            continue
        detected = detect_surah_from_query(konten)
        if detected:
            return detected

    # Fallback jika tidak ada penyebutan nama mentah, cari dari string sitasi formal terdekat
    last_reference = extract_last_reference(riwayat_percakapan, scan_items=scan_items)
    if ":" in last_reference:
        return last_reference.split(":", 1)[0].strip()
    return ""


def build_history_anchor(
    riwayat_percakapan,
    max_items: int = 6,
    max_item_chars: int = 220,
) -> str:
    """
    Merakit ringkasan jangkar teks linear (History Anchor String) yang memuat pasangan tanya-jawab dan rujukan terakhir dari satu turn interaksi sebelumnya.
    Tujuan: Menyediakan instruksi ringkas penentu intensi kueri bagi sub-komponen classifier atau query rewriter tanpa melampirkan teks chat penuh yang boros token.
    """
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
    """
    Menyusun teks blok riwayat percakapan bertingkat dengan alokasi batasan anggaran karakter (sliding window character constraint manager).
    Tujuan: Mengemas teks percakapan terakhir dalam format baris teks linear bersih (Pengguna: X / Asisten: Y) untuk disuntikkan ke dalam templat prompt RAG.
    """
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
            # Jika akumulasi karakter melampaui batas maksimum anggaran, potong kalimat terakhir secara adaptif (graceful cutoff)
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
    """
    Mengekstrak daftar kata kunci topik terpopuler dari riwayat chat terakhir dengan metode perhitungan frekuensi kemunculan (Frequency-based Term Extraction).
    Tujuan: Menemukan fokus kata kunci pembicaraan aktif masa lalu guna disuntikkan sebagai penambah bobot semantik pada kueri baru yang sangat pendek/ambigu.
    """
    counts: dict[str, int] = {}
    for item in list(riwayat_percakapan or [])[-max_items:]:
        konten = (getattr(item, "konten", "") or "").strip().lower()
        if not konten:
            continue
        normalized = re.sub(r"[^\w\s:']", " ", konten)
        for token in normalized.split():
            clean = token.strip(": ").strip()
            # Hanya ekstrak token kata kunci yang memiliki ukuran minimal 4 karakter dan bukan merupakan anggota kata henti (stopwords)
            if len(clean) < 4 or clean in _TOPIC_HINT_STOPWORDS:
                continue
            counts[clean] = counts.get(clean, 0) + 1

    # Mengurutkan kata kunci berdasarkan frekuensi terbanyak (primer), panjang karakter terpanjang (sekunder), dan alfabetis (tersier)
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
    """
    Membangun string representasi data riwayat percakapan sesi (Session Logs Generator) yang diatur ketat oleh limitasi giliran (turn limit) dan total karakter.
    Tujuan: Menjadi cadangan fungsional pembentuk string baris log interaksi Pengguna-Asisten dengan jaminan fail-safe eksekusi pengemasan string memori.
    """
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