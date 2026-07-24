# 1. Indeks Nama Surah (Contoh cari -> metadata.nama_surah: Al-Fatihah)
PUT /collections/quran_hybrid_collection/index
{
  "field_name": "metadata.nama_surah",
  "field_schema": "keyword"
}

# 2. Indeks Nomor Ayat (Contoh cari -> metadata.ayat: 1)
PUT /collections/quran_hybrid_collection/index
{
  "field_name": "metadata.ayat",
  "field_schema": "integer"
}

# 3. Indeks Nomor Juz (Contoh cari -> metadata.juz: 30)
PUT /collections/quran_hybrid_collection/index
{
  "field_name": "metadata.juz",
  "field_schema": "integer"
}

# 4. Indeks Kategori Surah (Contoh cari -> metadata.kategori_surah: Makiyyah)
PUT /collections/quran_hybrid_collection/index
{
  "field_name": "metadata.kategori_surah",
  "field_schema": "keyword"
}

# 5. Indeks Transliterasi/Teks Latin (Contoh cari -> metadata.transliterasi: Alhamdulillah)
PUT /collections/quran_hybrid_collection/index
{
  "field_name": "metadata.transliterasi",
  "field_schema": "text"
}

# 6. Indeks Terjemahan Indonesia (Contoh cari -> metadata.terjemahan: Maha Pengasih)
PUT /collections/quran_hybrid_collection/index
{
  "field_name": "metadata.terjemahan",
  "field_schema": "text"
}

# 7. Indeks Blok Konten Utama (Contoh cari -> page_content: Pembeda)
PUT /collections/quran_hybrid_collection/index
{
  "field_name": "page_content",
  "field_schema": "text"
}


GET /collections/quran_hybrid_collection