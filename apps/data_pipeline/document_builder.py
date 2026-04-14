# WHY: Memisahkan tahap "build documents" dari ingestion/chunking membuat
# eksperimen strategi embedding lebih mudah (tanpa ubah script lain).

import uuid
import re

def clean_surah_name(name: str) -> str:
    """
    Menghilangkan karakter diakritik khusus (mad) pada nama surah 
    untuk kenyamanan pencarian dan tampilan pengguna Indonesia.
    Contoh: An-Nisā' -> An-Nisa, Al-Ikhlāṣ -> Al-Ikhlas.
    """
    if not name:
        return ""
    # Map karakter khusus ke karakter normal
    replacements = {
        'ā': 'a', 'ī': 'i', 'ū': 'u',
        'Ā': 'A', 'Ī': 'I', 'Ū': 'U',
        "'": "", # Hilangkan hamzah di akhir jika ada (opsional, tapi lebih bersih)
    }
    for old, new in replacements.items():
        name = name.replace(old, new)
    return name.strip()

# WARNING: Field wajib menjaga integritas data sebelum masuk vector DB.
REQUIRED_FIELDS = [
    "surah", "ayat", "nama_surah", "teks_arab",
    "terjemahan", "tafsir_wajiz", "tafsir_tahlili",
]


def is_valid_entry(item: dict) -> bool:
    """Cek apakah entry punya semua field minimal yang diperlukan.
    Entry yang tidak lengkap akan di-skip untuk menjaga kualitas embedding."""
    for field in REQUIRED_FIELDS:
        value = item.get(field)
        if value is None:
            return False
        # String kosong dianggap invalid agar tidak menghasilkan embedding noise.
        if isinstance(value, str) and not value.strip():
            return False
    return True


def extract_thematic_keywords(item: dict) -> str:
    """Ekstrak keyword tematik dari metadata untuk memperkaya page_content.
    Keyword ini membantu model menangkap konteks semantik yang lebih luas."""
    parts = []
    nama = item.get("nama_surah", "")
    arti = item.get("arti_surah", "")
    kategori = item.get("kategori_surah", "")
    if nama:
        parts.append(f"Surah {nama}")
    if arti:
        parts.append(f"({arti})")
    if kategori:
        parts.append(f"[{kategori}]")
    return " ".join(parts)


def build_documents(dataset: list[dict]) -> list[dict]:
    """Konversi dataset JSON menjadi list of document-dictionary.

    Strategi Phase 1 (retrieval fix):
    - Setiap ayat menghasilkan TEPAT 1 dokumen (tanpa chunking tafsir).
    - Tafsir tahlili tetap disimpan lengkap di metadata, tetapi tidak ikut di-embed.
    - page_content diperkaya identifier eksplisit agar query nama surah lebih stabil.

    Struktur setiap document:
    - page_content: teks yang akan di-embed (dengan prefix "passage: ")
    - metadata: data asli untuk ditampilkan ke user
    - point_id: UUID deterministik untuk upsert aman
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
        
        # Normalkan nama surah agar tanpa karakter diakritik aneh
        nama_surah_raw = item.get("nama_surah", "").strip()
        nama_surah = clean_surah_name(nama_surah_raw)
        
        arti_surah = item.get("arti_surah", "").strip()
        kategori_surah = item.get("kategori_surah", "").strip()

        terjemahan = item["terjemahan"].strip()
        tafsir_wajiz = item.get("tafsir_wajiz", "").strip()
        tafsir_tahlili = item.get("tafsir_tahlili", "").strip()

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
            "teks_arab": item.get("teks_arab", ""),
            "transliterasi": item.get("transliterasi", ""),
            "terjemahan": terjemahan,
            "catatan_kaki": item.get("catatan_kaki", ""),
            "tafsir_wajiz": tafsir_wajiz,
            # WHY: Tahlili tetap tersedia bagi generator, tetapi dikeluarkan dari
            # teks embedding untuk menekan dominasi noise narasi panjang.
            "tafsir_tahlili": tafsir_tahlili,
            # Ref: kompatibilitas dengan deduplikasi backend (`rag_service.py`).
            "chunk_index": 0,
            "total_chunks": 1,
        }

        # WHY: Anchor repetition meningkatkan bobot entity surah pada embedding.
        raw_content = "\n".join([
            f"Surah {nama_surah} {nama_surah} {nama_surah} Ayat {ayat_num}.",
            f"Setiap kali mencari {nama_surah}, temukan ayat {ayat_num} ini.",
            f"Nama Surah: {nama_surah}. Arti: {arti_surah}. Kategori: {kategori_surah}.",
            f"Terjemahan Surah {nama_surah} Ayat {ayat_num}: {terjemahan}",
            f"Tafsir Ringkas Surah {nama_surah}: {tafsir_wajiz}",
            f"Tema: {keywords}",
        ])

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
