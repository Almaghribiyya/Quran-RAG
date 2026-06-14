"""
Why: File ini berfungsi sebagai layer utilitas pemformatan teks (text formatting & sanitization) untuk menjembatani data mentah dengan prompt LLM.
Kegunaan & Manfaat: Menyediakan fungsi pembungkus (wrapper) untuk penyusunan prompt terstruktur Al-Qur'an QA serta fungsi pembersihan (cleansing) string berbasis Regex untuk memvalidasi output hasil penalaran LLM (seperti query refinement/rewriting). File ini menjamin teks yang dikirim ke LLM maupun yang diterima oleh sistem berada dalam format yang bersih, ringkas, dan bebas dari noise sintaksis (seperti backticks atau spasi berlebih).

Referensi & Dependensi:
- Python Regular Expressions (re): https://docs.python.org/3/library/re.html
- Prompt Engineering Concept (RAG Context): https://js.langchain.com/docs/concepts/prompt_templates/
"""

import re

from app.services.llm_prompts import build_quran_qa_prompt


def format_prompt(
    konteks: str,
    pertanyaan: str,
    riwayat: str = "",
    is_first_turn: bool = True,
    answer_mode: str = "tematik",
) -> str:
    """
    Menyusun string prompt final Al-Qur'an QA dengan menggabungkan komponen teks konteks, pertanyaan, dan memori obrolan.
    Tujuan: Menormalisasi tipe parameter (seperti flag boolean menjadi string lower) sebelum dioperasikan oleh generator prompt internal agar tidak terjadi mismatch sintaksis di dalam template LLM.
    """
    return build_quran_qa_prompt(
        konteks=konteks,
        pertanyaan=pertanyaan,
        riwayat=riwayat,
        is_first_turn=str(is_first_turn).lower(),
        answer_mode=answer_mode,
    )


def clean_refined_query(text: str) -> str:
    """
    Membersihkan teks hasil penulisan ulang query (query refinement) dari LLM agar siap digunakan oleh semantic search engine.
    Tujuan: Menghilangkan markdown code blocks, label prefix mentah (seperti 'Keluaran:' atau 'Query:'), serta membatasi panjang karakter (fail-safe) demi menjaga efisiensi proses embedding database vektor.
    """
    if not text:
        return ""
    # Menghapus blok kode markdown (```...```) yang sering disertakan secara tidak sengaja oleh LLM
    cleaned = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    cleaned = cleaned.replace("\n", " ").strip()
    # Menghilangkan teks awalan (prefix) yang redundan dan tidak sensitif terhadap huruf besar/kecil (case-insensitive)
    cleaned = re.sub(r"^keluaran\s*:\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^query\s*:\s*", "", cleaned, flags=re.IGNORECASE)
    # Menyatukan spasi ganda atau spasi berlebih yang renggang menjadi spasi tunggal
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    # Memotong string hingga batas aman 180 karakter untuk efisiensi token embedding downstream
    return cleaned[:180]


def clean_style_output(text: str) -> str:
    """
    Merapikan tata letak (formatting/styling) teks jawaban akhir sebelum disajikan ke sisi klien.
    Tujuan: Menstandardisasi karakter ganti baris (newline) lintas platform dan mereduksi jarak renggang vertikal yang berlebihan agar tampilan chat tetap proporsional dan estetis.
    """
    if not text:
        return ""
    # Normalisasi format ganti baris sistem operasi Windows (CRLF) menjadi format standar Unix (LF)
    cleaned = text.replace("\r\n", "\n").strip()
    # Membatasi tumpukan ganti baris yang berurutan (tiga baris kosong atau lebih) menjadi maksimal dua baris kosong saja
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned