"""
Why: File ini mengelola utilitas manipulasi teks tingkat rendah (low-level text manipulation), pembatasan token (clipping), pembersihan tag internal LLM, dan post-processing format jawaban.
Kegunaan & Manfaat: Menjamin output teks dari LLM aman untuk dikonsumsi klien tanpa kebocoran prompt internal (tag `<think>`, instruksi sistem), menjaga konsistensi visual list (bullet points), serta mencegah overflow token pada context window memori.

Referensi & Dependensi:
- Regex Optimization: Python standard `re` module
- Token String Truncation Strategies in RAG Architecture
"""

import re


def clip_text(text: str, max_chars: int) -> str:
    """
    Memotong teks secara paksa (hard truncate) berdasarkan jumlah maksimal karakter.
    Tujuan: Digunakan sebagai guard-rail primitif untuk memotong substring mentah yang terlalu panjang agar tidak merusak batasan kapasitas payload.
    """
    if not text:
        return ""
    return text if len(text) <= max_chars else text[:max_chars].rstrip() + "..."


def clip_text_by_sentence(text: str, max_chars: int) -> str:
    """
    Memotong teks secara cerdas dengan mempertahankan keutuhan struktur kalimat terakhir.
    Tujuan: Menghindari pemotongan kata di tengah jalan (abrupt split) pada riwayat percakapan agar kalimat yang masuk ke memori tetap memiliki makna semantik yang utuh.
    """
    if not text:
        return ""
    text = text.strip()
    if len(text) <= max_chars:
        return text

    # Memisahkan teks berdasarkan tanda baca akhir kalimat yang diikuti oleh spasi
    sentences = re.split(r"(?<=[.!?])\s+", text)
    clipped: list[str] = []
    current_length = 0
    
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        
        # Kalkulasi proyeksi panjang karakter jika kalimat saat ini ditambahkan (termasuk spasi pemisah)
        projected = current_length + len(sentence) + (1 if clipped else 0)
        if projected > max_chars:
            break
        clipped.append(sentence)
        current_length = projected
        
    if clipped:
        return " ".join(clipped).strip()
    
    # Fallback ke pemotongan karakter biasa jika kalimat pertama sudah melebihi batas max_chars
    return text[:max_chars].rstrip() + "..."


def sanitize_llm_output(text: str) -> str:
    """
    Membersihkan output mentah LLM dari token pemikiran (reasoning/thinking tokens) dan tag pembungkus sistem.
    Tujuan: Mencegah kebocoran data instruksi sistem (system prompt leak) dan tag internal arsitektur RAG ke sisi pengguna (UI/Client).
    """
    if not text:
        return ""
        
    # 1. Bersihkan tag pemikiran (<think>...</think>) baik yang utuh maupun yang terpotong di tengah jalan
    sanitized = re.sub(r"<think\b[^>]*>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL)
    sanitized = re.sub(r"<think\b[^>]*>.*$", "", sanitized, flags=re.IGNORECASE | re.DOTALL)
    sanitized = re.sub(r"</?think\b[^>]*>", "", sanitized, flags=re.IGNORECASE)
    
    # 2. Eliminasi tag pembungkus struktur arsitektur data internal RAG
    sanitized = re.sub(
        r"</?(?:conversation_history|user_context|system|role|instructions|"
        r"refusal_message|final_reminder|session_state|output_format)\b[^>]*>",
        "",
        sanitized,
        flags=re.IGNORECASE,
    )
    
    # 3. Normalisasi kalimat-kalimat meta-instruksi yang dihasilkan model akibat jangkar context window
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
    
    # 4. Pembersihan sisa kata kunci sensitif sistem yang terlepas dari tag pembungkusnya
    sanitized = re.sub(
        r"(?i)\b(?:conversation_history|user_context|refusal_message|"
        r"final_reminder|session_state|output_format)\b",
        "",
        sanitized,
    )
    
    # 5. Reduksi newline berlebih untuk menjaga kerapian tata letak teks
    sanitized = re.sub(r"\n{3,}", "\n\n", sanitized)
    return sanitized.strip()


def postprocess_answer_by_mode(jawaban: str, answer_mode: str) -> str:
    """
    Melakukan standardisasi format teks, simbol bullet point, dan pembersihan komponen opsional berdasarkan mode respons.
    Tujuan: Menyelaraskan variasi gaya output markdown dari LLM agar sesuai dengan standarisasi komponen UI aplikasi.
    """
    if not jawaban:
        return ""
        
    # 1. Standardisasi karakter penanda baris baru (Line-ending normalization)
    cleaned = jawaban.replace("\r\n", "\n")
    cleaned = "\n".join(line.rstrip() for line in cleaned.split("\n"))
    
    # 2. Normalisasi berbagai bentuk anomali karakter bullet point (garis baru/simbol aneh) ke standar Markdown "-"
    cleaned = re.sub(r"(?m)^\s*[Ã¢â‚¬Â¢Ã¢â€”ÂÃ¢â€”Â¦Ã¢â€“Âª]\s*", "- ", cleaned)
    cleaned = re.sub(r"(?m)^\s*\*\s+", "- ", cleaned)
    cleaned = re.sub(r"(?m)^\s*(\d+)\)\s+", r"\1. ", cleaned)
    
    # 3. Penyeragaman format penulisan header "Pesan Moral"
    cleaned = re.sub(r"(?im)^\s*pesan\s+moral\s*[:\-]?\s*", "Pesan Moral: ", cleaned)
    
    # 4. Eliminasi label pertanyaan lanjutan agar tidak terjadi redundansi data dengan field terstruktur API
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
    
    # 5. Pemotongan bersyarat (conditional clipping) khusus untuk mode metadata/identitas (non-substansi penuh)
    if answer_mode in {"metadata", "identity"}:
        cleaned = re.sub(r"\n?\s*pesan\s+moral\s*:\s*.*?(?=\n\n|\Z)", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
        cleaned = re.sub(r"\n?\s*apakah\s+anda\s+ingin\s+saya\s+lanjutkan.*?(?=\n\n|\Z)", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
        cleaned = re.sub(r"(?i)\.?\s*informasi\s+ini\s+ditemukan\s+dalam\s+.*?(?=\n|$)", "", cleaned)
        cleaned = re.sub(r"\n{2,}", "\n", cleaned)
        
    # 6. Finalisasi pembatasan spasi vertikal antar paragraf
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()