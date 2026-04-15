# Evaluasi Performa Sistem Tanya Jawab Al-Qur'an

Modul ini digunakan untuk evaluasi end-to-end kualitas jawaban sistem RAG Al-Qur'an.
Setelah konsolidasi, alur evaluasi aktif dipusatkan melalui `run_evaluation.py`.

WHY:
- Menjaga satu jalur evaluasi aktif agar operasional sederhana dan hasil mudah diaudit.

WARNING:
- Jangan menambah command/script baru di README tanpa sinkronisasi implementasi aktual (termasuk perubahan endpoint backend).
- Jangan ubah struktur event SSE atau kontrak API `/api/ask/stream` tanpa update evaluator dan klien sekaligus.

Ref:
- `apps/evaluation/run_evaluation.py`
- `apps/evaluation/eval_core/pipeline.py`
- `docs/governance/change_ledger.md`

## Ringkasan Arsitektur

Eksekusi utama:
- `run_evaluation.py` → entrypoint CLI

Modul internal:
- `eval_core/pipeline.py` → orkestrasi alur evaluasi
- `eval_core/api_client.py` → health check backend + request kasus uji (SSE parsing)
- `eval_core/metrics.py` → Ragas (Faithfulness, Relevancy, etc.), Negative Rejection
- `eval_core/reporting.py` → ringkasan terminal + ekspor CSV
- `eval_core/utils.py` dan `eval_core/constants.py` → utilitas + konstanta

**Catatan Architektur (April 2026):**
- Backend menyediakan satu endpoint tunggal: `/api/ask/stream` (SSE berbasis).
- Evaluator mengkonsumsi response stream dan melakukan parsing event SSE secara internal.
- Tidak ada fallback endpoint lama (sinkron `/api/ask`); semua evaluasi modern melalui SSE.

## Metrik yang Dipakai (Ragas 0.2.1)

| Metrik | Deskripsi |
|--------|-----------|
| Faithfulness | Seberapa setia jawaban terhadap konteks ayat yang ditemukan (Groundedness) |
| Answer Relevancy | Seberapa relevan jawaban terhadap pertanyaan user |
| Answer Correctness | Kesamaan makna semantik jawaban sistem vs jawaban referensi |
| Context Precision | Kualitas dokumen yang diambil dari Vector DB |
| Negative Rejection | Akurasi penolakan pertanyaan di luar domain Al-Qur'an (Custom) |

## Prasyarat

1. Backend aktif (`apps/backend`) dan bisa diakses dari evaluator.
2. Qdrant sudah berisi data ayat.
3. Python 3.10+.
4. API key evaluator (Ragas menggunakan model Gemini/LLM untuk judging):
   - `GEMINI_API_KEY` (Rekomendasi)

## Instalasi

```bash
cd apps/evaluation
pip install -r requirements.txt
```

## Quick Start

### Evaluasi penuh (Ragas 0.2.1)

```bash
python run_evaluation.py --api-url http://localhost:8000
```

Backend akan otomatis memanggil `/api/ask/stream` untuk setiap pertanyaan uji.

### Evaluasi cepat (Subset terbatas)

```bash
python run_evaluation.py \
  --api-url http://localhost:8000 \
  --dataset apps/evaluation/eval_dataset_quick_dev.json \
  --max-cases 2
```

### Dengan autentikasi Firebase

```bash
python run_evaluation.py --auth-token YOUR_FIREBASE_TOKEN
```

## Opsi CLI penting

- `--dataset <path>` → gunakan dataset custom (default: eval_dataset.json)
- `--max-cases N` → batas jumlah baris evaluasi
- `--top-k N` → jumlah referensi yang ditarik dari backend
- `--query-delay-seconds X` → jeda antar request (proteksi Rate Limit)
- `--eval-model <model>` → ganti model judge (default: gemini-1.5-flash)
- `--local-metrics-only` → mode debug tanpa LLM judge (Negative Rejection)

WARNING:
- `--local-metrics-only` ditujukan untuk iterasi cepat anti-rate-limit, bukan pengganti evaluasi final penuh.

Lihat help lengkap:

```bash
python run_evaluation.py --help
```

## Struktur Output

Output default berada di `apps/evaluation/results/`:

```text
hasil_evaluasi_YYYYMMDD_HHMMSS.csv
deepeval_detail_YYYYMMDD_HHMMSS.csv
bertscore_detail_YYYYMMDD_HHMMSS.csv
ringkasan_metrik_YYYYMMDD_HHMMSS.csv
```

## Dataset

- `apps/evaluation/eval_dataset.json` → dataset utama
- `apps/evaluation/eval_dataset_quick_dev.json` → dataset cepat untuk iterasi

Format kasus:

```json
{
  "id": 26,
  "kategori": "akidah",
  "topik": "Surga dan Neraka",
  "pertanyaan": "Bagaimana Al-Qur'an menggambarkan surga?",
  "jawaban_referensi": "Al-Qur'an menggambarkan surga sebagai ...",
  "should_answer": true
}
```

Untuk kasus penolakan, set `should_answer` ke `false` dan `jawaban_referensi` boleh kosong.

## Interpretasi Hasil

Target operasional saat ini:
- Faithfulness ≥ 0.80
- Answer Relevancy ≥ 0.80
- BERTScore F1 ≥ 0.80
- Negative Rejection ≥ 80% (target akhir domain: 100%)

Catatan:
- Jika evaluator eksternal tidak stabil (`rate limit` / validasi JSON gagal), gunakan `--skip-deepeval` atau `--local-metrics-only` untuk menjaga iterasi tetap berjalan.

Ref:
- `apps/evaluation/eval_core/metrics.py`
- `apps/evaluation/eval_core/pipeline.py`

## Catatan Konsolidasi Modul

Script berikut sudah dihapus dari modul evaluasi:
- `ablation_study.py`
- `run_ab_evaluation.py`
- `generate_sidang_summary.py`
- `run_uat_semi_automated.py`

Jika butuh eksperimen A/B atau UAT semi-otomatis lagi, buat script terpisah baru berbasis `run_evaluation.py` agar arsitektur tetap sederhana.
