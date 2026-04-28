"""
Why: File ini memisahkan logika penyiapan dokumen dan pembersihan teks dari skrip ingestion dan chunking. Hal ini memudahkan eksperimen strategi chunking atau embedding tanpa merusak alur data pipeline.
Kegunaan & Manfaat: Melakukan pembersihan data mentah (sanitization), ekstraksi kata kunci, dan pembentukan payload dokumen yang siap untuk di-embed dan disimpan ke Vector DB.

Referensi & Dependensi:
- Python Unicode Data: https://docs.python.org/3/library/unicodedata.html
- Python Regular Expressions: https://docs.python.org/3/library/re.html
- UUID Generation: https://docs.python.org/3/library/uuid.html
"""

import uuid
import re
import html
import unicodedata

def clean_surah_name(name: str) -> str:
    """
    Menghilangkan karakter diakritik khusus (mad) pada nama surah untuk kenyamanan pencarian dan tampilan pengguna Indonesia.
    Tujuan: Standardisasi nama surah agar query string tidak terpengaruh oleh variasi penulisan.
    Contoh: An-Nisā' -> An-Nisa, Al-Ikhlāṣ -> Al-Ikhlas.
    """
    if not name:
        return ""
    decomposed = unicodedata.normalize("NFKD", name)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    stripped = stripped.replace("'", "")
    return stripped.strip()


def normalize_text(text: str) -> str:
    """
    Menghapus spasi berlebih pada teks (menjadi single space).
    Tujuan: Merapikan format teks agar lebih bersih saat di-encode oleh embedding model.
    """
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def sanitize_text(text: str, strip_diacritics: bool = False) -> str:
    """
    Sanitasi teks dari HTML entity/tag dan whitespace berlebih.
    Tujuan: Mencegah tag HTML masuk sebagai noise ke dalam embedding, strip_diacritics dipakai untuk field latin agar stabil saat retrieval.
    """
    if not text:
        return ""

    cleaned = html.unescape(str(text))
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = normalize_text(cleaned)

    if strip_diacritics:
        decomposed = unicodedata.normalize("NFKD", cleaned)
        cleaned = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
        cleaned = cleaned.replace("'", "")
        cleaned = normalize_text(cleaned)

    return cleaned

# WARNING: Hanya field identitas minimal yang wajib.
# Metadata deskriptif lain boleh kosong sesuai data sumber resmi.
REQUIRED_FIELDS = ["surah", "ayat","juz", "halaman", "nama_surah", "arti_surah", "kategori_surah", "teks_arab","terjemahan", "transliterasi"]


def is_valid_entry(item: dict) -> bool:
    """
    Cek apakah entry punya semua field minimal yang diperlukan (REQUIRED_FIELDS).
    Tujuan: Memastikan integritas data; entry yang tidak lengkap akan di-skip untuk menjaga kualitas embedding.
    """
    if not isinstance(item, dict):
        return False

    for field in REQUIRED_FIELDS:
        value = item.get(field)
        if value is None:
            return False
        if isinstance(value, str) and not value.strip():
            return False
    return True


def extract_thematic_keywords(item: dict) -> str:
    """
    Ekstrak keyword tematik dari metadata untuk memperkaya page_content.
    Tujuan: Membantu model menangkap konteks semantik yang lebih luas di luar teks terjemahan biasa.
    """
    def _take_words(text: str, max_words: int) -> str:
        cleaned = sanitize_text(text)
        if not cleaned:
            return ""
        tokens = cleaned.split()
        return " ".join(tokens[:max_words])

    parts = []
    nama = sanitize_text(item.get("nama_surah", ""), strip_diacritics=True)
    arti = sanitize_text(item.get("arti_surah", ""), strip_diacritics=True)
    kategori = sanitize_text(item.get("kategori_surah", ""), strip_diacritics=True)
    catatan_kaki = _take_words(item.get("catatan_kaki", ""), 16)
    terjemahan = _take_words(item.get("terjemahan", ""), 20)
    tafsir_wajiz = _take_words(item.get("tafsir_wajiz", ""), 20)
    tafsir_tahlili = _take_words(item.get("tafsir_tahlili", ""), 20)

    if nama:
        parts.append(f"Surah {nama}")
    if arti:
        parts.append(f"({arti})")
    if kategori:
        parts.append(f"[{kategori}]")
    if catatan_kaki:
        parts.append(f"Catatan kaki: {catatan_kaki}")
    if terjemahan:
        parts.append(f"Terjemahan kunci: {terjemahan}")
    if tafsir_wajiz:
        parts.append(f"Tafsir Wajiz kunci: {tafsir_wajiz}")
    if tafsir_tahlili:
        parts.append(f"Tafsir Tahlili kunci: {tafsir_tahlili}")

    return " ".join(parts)


def build_documents(dataset: list[dict]) -> list[dict]:
    """
    Konversi dataset JSON menjadi list of document-dictionary.
    Tujuan: Menyiapkan struktur data akhir (page_content, metadata, point_id) yang siap dikirim ke Qdrant, menerapkan filter dan formasi payload spesifik (seperti prefix passage).
    """
    documents = []
    skipped_incomplete = 0

    for item in dataset:
        # WHY: Drop entry invalid lebih aman daripada mengindeks data parsial.
        if not is_valid_entry(item):
            skipped_incomplete += 1
            continue

        surah_num = item["surah"]
        ayat_num = item["ayat"]
        
        nama_surah_raw = sanitize_text(item.get("nama_surah", ""), strip_diacritics=True)
        nama_surah = clean_surah_name(nama_surah_raw)

        arti_surah = sanitize_text(item.get("arti_surah", ""), strip_diacritics=True)
        kategori_surah = sanitize_text(item.get("kategori_surah", ""), strip_diacritics=True)

        teks_arab = sanitize_text(item.get("teks_arab", ""), strip_diacritics=False)
        transliterasi = sanitize_text(item.get("transliterasi", ""), strip_diacritics=True)
        catatan_kaki = sanitize_text(item.get("catatan_kaki", ""), strip_diacritics=False)
        terjemahan = sanitize_text(item.get("terjemahan", ""), strip_diacritics=False)
        tafsir_wajiz = sanitize_text(item.get("tafsir_wajiz", ""), strip_diacritics=False)
        tafsir_tahlili = sanitize_text(item.get("tafsir_tahlili", ""), strip_diacritics=False)

        # WHY: Keyword tematik membantu query konsep; anchor surah tetap dipertegas
        # agar named-entity query tidak kalah oleh tema umum lintas surah.
        keywords = extract_thematic_keywords(item)

        # Payload metadata disimpan untuk UI/reference, bukan untuk embedding.
        metadata = {
            "surah": surah_num,
            "ayat": ayat_num,
            "juz": item.get("juz", 0),
            "halaman": item.get("halaman", 0),
            "nama_surah": nama_surah,
            "arti_surah": arti_surah,
            "kategori_surah": kategori_surah,
            "teks_arab": teks_arab,
            "transliterasi": transliterasi,
            "terjemahan": terjemahan,
            "catatan_kaki": catatan_kaki,
            "tafsir_wajiz": tafsir_wajiz,
            # WHY: Tahlili tetap tersedia bagi generator, tetapi dikeluarkan dari
            # teks embedding untuk menekan dominasi noise narasi panjang.
            "tafsir_tahlili": tafsir_tahlili,
            # Ref: kompatibilitas dengan deduplikasi backend (`rag_service.py`).
            "chunk_index": 0,
            "total_chunks": 1,
        }

        raw_content = " ".join([
            f"Surah {nama_surah} Ayat {ayat_num}.",
            f"Arti Surah: {arti_surah}. Kategori: {kategori_surah}.",
            f"Terjemahan: {terjemahan}",
            f"Tafsir Ringkas: {tafsir_wajiz}",
            f"Tema: {keywords}",
        ]).strip()

        # WARNING: Prefix `passage:` wajib untuk konsistensi skema E5.
        page_content = f"passage: {raw_content}"

        # WHY: UUID deterministik mencegah duplikasi saat re-run upsert.
        point_id = str(uuid.uuid5(
            uuid.NAMESPACE_DNS,
            f"quran-rag-{surah_num}-{ayat_num}"
        ))

        documents.append({
            "page_content": page_content,
            "metadata": metadata,
            "point_id": point_id,
        })

    print(f"  Data cleansing report:")
    print(f"    - Skipped (incomplete data): {skipped_incomplete} entries")
    print(f"    - Total dokumen (1 dokumen per ayat): {len(documents)}")

    return documents
