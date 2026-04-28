"""
Why: Ingestion dipisah dari indexing agar proses akuisisi data resmi Kemenag bisa divalidasi dulu sebelum tahap embedding/upload Qdrant. Script ini mengutamakan integritas dataset (resume + cleansing anomali).
Kegunaan & Manfaat: Script ini mengunduh dataset Al-Qur'an secara utuh beserta tafsirnya, melakukan pembersihan karakter (cleansing anomali), dan menyimpannya secara lokal (checkpointing) agar tahan terhadap gangguan jaringan.

Referensi & Dependensi:
- Requests Library: https://requests.readthedocs.io/en/latest/
- API Al-Qur'an Kemenag (Referensi Resmi): https://quran.kemenag.go.id/ (Catatan: API internal lpmqkemenag digunakan di sini)
"""

import requests
import json
import time
import re
import sys
import os
import argparse
import html
from pathlib import Path
from config import settings

# WHY: Menggunakan settings terpusat dari config.py.
BASE_URL = "https://quran-api.lpmqkemenag.id/api-alquran"
API_TOKEN = settings.KEMENAG_API_TOKEN
FILE_NAME = settings.DATASET_PATH

if not API_TOKEN:
    print(f"ERROR: KEMENAG_API_TOKEN tidak ditemukan. Harap isi di file .env")
    sys.exit(1) 

HEADERS = {
    "Authorization": API_TOKEN,
    "user": "agusns"
}


BROKEN_TEXT_REPLACEMENTS = {
    "\u0091": "'",
    "\u0092": "'",
    "\u0093": '"',
    "\u0094": '"',
    "\u0096": "-",
    "\u0097": "-",
    "\u00a0": " ",
    "′": "'",
    "‘": "'",
    "’": "'",
    "“": '"',
    "”": '"',
    "±": "a",
    "²": "u",
    "³": "i",
    "µ": "u",
    "¡": "s",
    "¦": "h",
    "¥": "h",
    "£": "kh",
    "¤": "z",
    "©": "i",
    "®": "a",
    "¯": "t",
    "°": "t",
}


def sanitize_text_noise(teks: str) -> str:
    """
    Membersihkan teks dari karakter anomali (broken text replacements) berdasarkan kamus BROKEN_TEXT_REPLACEMENTS.
    Tujuan: Menghilangkan noise karakter yang tidak standar dari sumber data mentah.
    """
    if not teks:
        return ""

    clean = str(teks)
    for source, target in BROKEN_TEXT_REPLACEMENTS.items():
        clean = clean.replace(source, target)

    clean = re.sub(r"[\u0080-\u009f]", "", clean)
    clean = re.sub(r"\s+", " ", clean)
    return clean.strip()


def bersihkan_html(teks: str) -> str:
    """
    Membersihkan tag HTML dari teks tafsir yang dikembalikan oleh API (khususnya field tahlili).
    Tujuan: Mengambil hanya konten teks bersih yang relevan untuk indexing, membuang markup yang tidak penting.
    """
    if not teks: return ""
    clean = html.unescape(str(teks))
    clean = re.sub(r'<[^>]+>', ' ', clean)
    clean = " ".join(clean.split())
    return sanitize_text_noise(clean)


def normalize_text(teks: str) -> str:
    """
    Normalisasi teks untuk menurunkan noise embedding (decode HTML entities, hapus spasi/newline berlebih).
    Tujuan: Mendapatkan bentuk teks standar tanpa ada spasi berulang.
    """
    if not teks:
        return ""
    clean = html.unescape(str(teks))
    clean = re.sub(r"\s+", " ", clean)
    return sanitize_text_noise(clean)


# Dataset output dipakai oleh `document_builder.py`/`chunking.py`.
dataset_quran = []
start_surah = 1


def _parse_args() -> argparse.Namespace:
    """
    Memproses argumen command-line untuk script ingestion.
    Tujuan: Memungkinkan flag opsi seperti --force-refresh untuk memulai unduhan ulang dari awal.
    """
    parser = argparse.ArgumentParser(
        description="Ingestion dataset Al-Qur'an Kemenag dengan mode resume + idempotency guard."
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Abaikan dataset lokal lama dan unduh ulang dari Surah 1.",
    )
    return parser.parse_args()


args = _parse_args()
if args.force_refresh:
    print("Mode --force-refresh aktif: dataset lokal akan dibangun ulang dari awal.")


def _build_existing_key_set(rows: list[dict]) -> set[tuple[int, int]]:
    """
    Membangun set key unik (surah, ayat) dari dataset yang sudah diunduh.
    Tujuan: Digunakan untuk pengecekan idempotency agar tidak ada duplikasi data ayat saat resume.
    """
    keys: set[tuple[int, int]] = set()
    for row in rows:
        try:
            keys.add((int(row.get("surah", 0)), int(row.get("ayat", 0))))
        except (TypeError, ValueError):
            continue
    return keys


def _append_unique_ayat(rows: list[dict], existing_keys: set[tuple[int, int]], payload: dict) -> bool:
    """
    Menambahkan payload ayat baru ke dalam list baris jika belum ada di dalam existing_keys.
    Tujuan: Guard idempotency eksplisit untuk mencegah duplikasi ayat saat script dijalankan ulang (resume).
    """
    # WHY: Guard idempotency eksplisit untuk mencegah duplikasi ayat saat script
    # dijalankan ulang setelah crash/interupsi di tengah proses.
    key = (int(payload["surah"]), int(payload["ayat"]))
    if key in existing_keys:
        return False
    rows.append(payload)
    existing_keys.add(key)
    return True

# WHY: Resume mencegah unduh ulang 114 surah ketika proses terhenti.
# Cleansing mencegah "dataset tampak lengkap" tapi tafsir kosong di sebagian ayat.
if os.path.exists(FILE_NAME) and not args.force_refresh:
    try:
        with open(FILE_NAME, "r", encoding="utf-8") as f:
            dataset_quran = json.load(f)
            
            if dataset_quran:
                surah_bermasalah = None
                
                # Heuristik anomali: kedua field tafsir kosong menandakan fetch rusak.
                for item in dataset_quran:
                    if item["tafsir_wajiz"] == "" and item["tafsir_tahlili"] == "":
                        surah_bermasalah = item["surah"]
                        break
                
                if surah_bermasalah:
                    start_surah = surah_bermasalah
                    print(f"Data tidak utuh terdeteksi mulai Surah {start_surah}. Membersihkan anomali...")
                else:
                    # WHY: Checkpoint disimpan per-surah selesai, jadi resume aman dimulai
                    # dari surah berikutnya tanpa mengunduh ulang surah terakhir.
                    last_completed_surah = int(dataset_quran[-1]["surah"])
                    start_surah = last_completed_surah + 1

                # WHY: Re-download hanya diperlukan ketika ditemukan surah bermasalah.
                if surah_bermasalah:
                    dataset_quran = [item for item in dataset_quran if item["surah"] < start_surah]
                
                if start_surah > 114:
                    print("Data sudah lengkap 114 Surah. Proses dihentikan.")
                    sys.exit(0)
                    
                print(f"Melanjutkan akuisisi dari awal Surah ke-{start_surah}...")
    except json.JSONDecodeError:
        # file json-nya rusak total, lebih aman mulai dari nol
        print("File JSON rusak, memulai proses dari awal...")

existing_ayat_keys = _build_existing_key_set(dataset_quran)
if existing_ayat_keys:
    print(f"Idempotency guard aktif: {len(existing_ayat_keys)} key ayat unik terdeteksi di dataset lokal.")

# Tahap 1: Ambil metadata 114 surah sebagai referensi enrichment.
print("1. Mengambil metadata 114 Surah...")
try:
    res_surah = requests.get(f"{BASE_URL}/surah/local/1/114", headers=HEADERS).json()
except Exception as e:
    print(f"ERROR: Gagal menghubungi server Kemenag. Detail: {e}")
    sys.exit(1)

data_surah_list = res_surah.get('data', [])
if not data_surah_list:
    print("ERROR: Gagal mendapatkan daftar Surah. Token kedaluwarsa atau limit habis.")
    sys.exit(1)

# WHY: Lookup dictionary lebih cepat dan mengurangi parsing berulang.
surah_metadata = {
    s['id']: {
        "nama_surah": s['nama'],
        "arti_surah": s['arti'],
        "kategori": s['kategori'],
        "jumlah_ayat": s['jmlAyat']
    } for s in data_surah_list
} 

print("2. Memulai proses akuisisi Ayat dan Tafsir secara utuh...")

for surah_num in range(start_surah, 115):
    try:
        # Ambil seluruh ayat per surah agar checkpoint bisa disimpan granular.
        res_ayat = requests.get(f"{BASE_URL}/ayat/local/{surah_num}", headers=HEADERS).json()
        
        # WHY: Hentikan loop saat limit tercapai, lanjutkan nanti via resume.
        if res_ayat.get("code") == 429 or res_ayat.get("res") == "error":
            print(f"PERINGATAN: Limit API harian tercapai saat mengakses Surah {surah_num}.")
            break
            
        data_ayat = res_ayat.get('data', [])
        
        inserted_count = 0
        skipped_duplicate_count = 0

        for ayat_data in data_ayat:
            # ID global dibutuhkan endpoint tafsir granular per ayat.
            ayat_global_id = ayat_data["id"] 
            tafsir_data = None
            
            # WHY: Retry pendek menutup gangguan transien pada endpoint tafsir.
            for _ in range(3): 
                try:
                    res_tafsir = requests.get(
                        f"{BASE_URL}/ayat/local/tafsir/{ayat_global_id}",
                        headers=HEADERS,
                        timeout=10
                    ).json()
                    
                    if res_tafsir.get("code") == 429 or res_tafsir.get("res") == "error":
                        raise Exception("Limit Tercapai")
                    
                    if res_tafsir.get("data"):
                        tafsir_data = res_tafsir["data"][0]
                        break 
                except Exception:
                    # Backoff sederhana agar tidak spam endpoint saat error beruntun.
                    time.sleep(1)
            
            # WARNING: Fail-fast dipilih untuk menjaga integritas dataset teologis.
            if tafsir_data is None:
                raise Exception(
                    f"Gagal mengambil tafsir untuk Surah {surah_num} Ayat {ayat_data['ayat']}. "
                    "Koneksi diputus agar data tidak bolong."
                )
            
            # Normalisasi payload: satukan ayat + tafsir + metadata surah.
            payload = {
                "surah": surah_num,               
                "ayat": ayat_data["ayat"],        
                "juz": ayat_data["juz"],
                "halaman": ayat_data["halaman"], 
                "nama_surah": surah_metadata[surah_num]["nama_surah"],
                "arti_surah": surah_metadata[surah_num]["arti_surah"],
                "kategori_surah": surah_metadata[surah_num]["kategori"],
                "terjemahan": normalize_text(ayat_data.get("terjemah", "")),
                "tafsir_wajiz": normalize_text(tafsir_data.get("teks", "")),
                "teks_arab": ayat_data.get("teks_msi_usmani", ""),
                "transliterasi": normalize_text(ayat_data.get("teks", "")), 
                "catatan_kaki": normalize_text(ayat_data.get("teks_foot", "")), 
                "tafsir_tahlili": bersihkan_html(tafsir_data.get("tahlili", ""))
            }

            if _append_unique_ayat(dataset_quran, existing_ayat_keys, payload):
                inserted_count += 1
            else:
                skipped_duplicate_count += 1

            # WHY: Throttling eksplisit untuk etika penggunaan API publik.
            time.sleep(1)
            
        print(
            f"Surah {surah_num} - Insert {inserted_count} ayat, "
            f"skip duplikat {skipped_duplicate_count}."
        )
        
        # WHY: Checkpoint per surah menekan risiko kehilangan progres besar.
        with open(FILE_NAME, "w", encoding="utf-8") as file:
            json.dump(dataset_quran, file, ensure_ascii=False, indent=2)
            
    except Exception as e:
        # Data sebelumnya aman karena checkpoint dilakukan setiap surah.
        print(f"Proses terhenti pada Surah {surah_num}: {e}")
        break 

print("\nPROSES AKUISISI SELESAI ATAU TERHENTI.")
