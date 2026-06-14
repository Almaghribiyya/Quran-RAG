"""
Why: File ini mengelola proses ekstraksi, pembersihan, dan perakitan ringkasan (summary) riwayat percakapan secara berbasis aturan (rule-based).
Kegunaan & Manfaat: Menjamin ringkasan riwayat percakapan tetap bersih dari redundansi referensi ayat, aman dari kebocoran token (context window mitigation), dan terhindar dari halusinasi klaim sebelum diumpankan kembali ke LLM.

Referensi & Dependensi:
- Context Window Management: https://fastapi.tiangolo.com/tutorial/response-model/
- Rule-based Text Sanitization (Regex): Python standard `re` library
"""

import re
from typing import Iterable

from app import messages
from app.services.rag_references import (
    extract_reference_keys_from_text,
    remove_unsupported_reference_mentions,
    validate_summary_claims_against_history,
)
from app.services.rag_text import clip_text


def strip_reference_mentions_for_summary(text: str) -> str:
    """
    Membersihkan sitasi, anotasi, dan penyebutan format referensi ayat dari teks.
    Tujuan: Menghilangkan teks penciri rujukan spesifik agar ringkasan terfokus hanya pada esensi topik substantif, sekaligus menghemat ruang token memori.
    """
    if not text:
        return ""
    
    # 1. Potong blok rujukan ayat akhir yang sering digenerasikan secara formal
    cleaned = re.sub(r"(?is)\*\*?\s*rujukan\s+ayat\s*:.*$", "", text)
    
    # 2. Eliminasi pola penyebutan inline dengan awalan konjungsi (e.g., "dalam Surah Al-Baqarah: 183")
    cleaned = re.sub(
        r"\b(?:dalam|pada|tentang|mengenai)\s+(?:surah\s+)?"
        r"[A-Za-z][A-Za-z'\-]*(?:[\s\-][A-Za-z][A-Za-z'\-]*){0,3}\s*:\s*\d{1,3}\b",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    
    # 3. Eliminasi pola langsung nama surah diikuti tanda titik dua dan nomor ayat
    cleaned = re.sub(
        r"\b(?:surah\s+)?[A-Za-z][A-Za-z'\-]*(?:[\s\-][A-Za-z][A-Za-z'\-]*){0,3}\s*:\s*\d{1,3}\b",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    
    # 4. Eliminasi penyebutan referensi yang dibungkus dalam tanda kurung (e.g., "pada Surah (2:183)")
    cleaned = re.sub(
        r"\b(?:dalam|pada|tentang|mengenai)\s+(?:surah\s+)?"
        r"[A-Za-z][A-Za-z'\-]*(?:[\s\-][A-Za-z][A-Za-z'\-]*){0,3}\s*\(\s*\d{1,3}\s*:\s*\d{1,3}\s*\)",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    
    # 5. Sinkronisasi silang komponen rujukan untuk memastikan tidak ada sisa sitasi tidak valid yang tertinggal
    mentioned_refs = extract_reference_keys_from_text(cleaned)
    cleaned = remove_unsupported_reference_mentions(cleaned, mentioned_refs)
    
    # 6. Pembersihan artefak struktural (formatting cleanup) akibat pemotongan regex sebelumnya
    cleaned = re.sub(r"\b(dalam|pada|tentang|mengenai)\s*(?=[.,;:!?]|$)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\(\s*\)", "", cleaned)
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{2,}", "\n", cleaned)
    
    return cleaned.strip(" \n-:")


def build_history_only_summary(riwayat_percakapan, history_turn_limit: int) -> str:
    """
    Mengonstruksi ringkasan teks terstruktur dari beberapa giliran percakapan terakhir.
    Tujuan: Menyediakan representasi memori jangka pendek yang padat dan akurat untuk memandu arah percakapan multi-turn tanpa membebani context window LLM.
    """
    if not riwayat_percakapan:
        return "Belum ada riwayat percakapan yang bisa diringkas."

    # Membatasi pemrosesan hanya pada rentang window giliran aktif yang ditentukan
    recent_items = list(riwayat_percakapan)[-history_turn_limit:]
    user_messages: list[str] = []
    ai_messages: list[str] = []
    
    for item in recent_items:
        # Sanitasi teks sebelum dilakukan kalkulasi panjang karakter
        konten = strip_reference_mentions_for_summary((getattr(item, "konten", "") or "").strip())
        if not konten:
            continue
            
        peran = (getattr(item, "peran", "") or "").lower().strip()
        
        # Kliping ukuran string dengan batas asimetris (User vs AI) untuk efisiensi representasi memori
        if peran == "user":
            user_messages.append(clip_text(konten, 140))
        elif peran == "ai":
            ai_messages.append(clip_text(konten, 180))

    # Penyusunan komponen teks ringkasan untuk kebutuhan injeksi prompt internal
    lines = ["Ringkasan percakapan saat ini:"]
    if user_messages[-3:]:
        lines.append("- Topik yang ditanyakan pengguna: " + " | ".join(user_messages[-3:]))
    if ai_messages[-2:]:
        lines.append("- Inti jawaban yang sudah diberikan: " + " | ".join(ai_messages[-2:]))
    lines.append(messages.SUMMARY_CONTINUATION_MESSAGE)
    
    # Validasi akhir untuk menjamin integritas fakta ringkasan terhadap kebenaran riwayat asli (Anti-Hallucination Guard)
    return validate_summary_claims_against_history("\n".join(lines), riwayat_percakapan)


def iter_summary_tokens(summary_text: str) -> Iterable[str]:
    """
    Generator berbasis tokenisasi spasi untuk mengalirkan (stream) teks ringkasan.
    Tujuan: Mendukung mekanisme streaming atau pemrosesan sekuensial per token pada layer penyusun prompt/log.
    """
    for chunk in re.findall(r"\S+\s*", summary_text):
        yield chunk