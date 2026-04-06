# Evaluasi Performa Sistem Tanya Jawab Al-Qur'an

Modul ini digunakan untuk evaluasi end-to-end kualitas jawaban sistem RAG Al-Qur'an.
Setelah konsolidasi, alur evaluasi aktif dipusatkan melalui `run_evaluation.py`.

WHY:
- Menjaga satu jalur evaluasi aktif agar operasional sederhana dan hasil mudah diaudit.

WARNING:
- Jangan menambah command/script baru di README tanpa sinkronisasi implementasi aktual.
- Jangan ubah arti target metrik tanpa pembaruan dokumen governance/report.

Ref:
- `apps/evaluation/run_evaluation.py`
- `apps/evaluation/eval_core/pipeline.py`
- `docs/governance/change_ledger.md`

## Ringkasan Arsitektur

Eksekusi utama:
- `run_evaluation.py` → entrypoint CLI

Modul internal:
- `eval_core/pipeline.py` → orkestrasi alur evaluasi
- `eval_core/api_client.py` → health check backend + request kasus uji
- `eval_core/metrics.py` → DeepEval, BERTScore, Negative Rejection
- `eval_core/reporting.py` → ringkasan terminal + ekspor CSV
- `eval_core/utils.py` dan `eval_core/constants.py` → utilitas + konstanta

## Metrik yang Dipakai

| Metrik | Deskripsi |
|--------|-----------|
| Faithfulness | Apakah jawaban benar-benar grounded pada konteks ayat yang diambil |
| Answer Relevancy | Apakah jawaban menjawab pertanyaan secara langsung |
| BERTScore (P/R/F1) | Kemiripan semantik jawaban sistem vs jawaban referensi |
| Negative Rejection | Akurasi penolakan pertanyaan di luar domain Al-Qur'an |

## Prasyarat

1. Backend aktif (`apps/backend`) dan bisa diakses dari evaluator.
2. Qdrant sudah berisi data ayat.
3. Python 3.10+.
4. API key evaluator (jika memakai DeepEval eksternal):
   - `GEMINI_API_KEY` atau
   - `GROQ_API_KEY`

## Instalasi

```bash
cd apps/evaluation
pip install -r requirements.txt
```

## Quick Start

### Evaluasi penuh

```bash
python run_evaluation.py --api-url http://localhost:8000
```

### Evaluasi cepat (tanpa DeepEval)

```bash
python run_evaluation.py \
  --api-url http://localhost:8000 \
  --skip-deepeval \
  --dataset apps/evaluation/eval_dataset_quick_dev.json \
  --top-k 1 \
  --max-cases 2
```

### Mode anti-limit token (proxy metrik lokal)

```bash
python run_evaluation.py \
  --api-url http://127.0.0.1:8003 \
  --local-metrics-only
```

### Dengan autentikasi Firebase

```bash
python run_evaluation.py --auth-token YOUR_FIREBASE_TOKEN
```

## Opsi CLI penting

- `--skip-deepeval` → hanya BERTScore + Negative Rejection
- `--skip-bertscore` → hanya DeepEval + Negative Rejection
- `--dataset <path>` → ganti dataset
- `--max-cases N` → batasi jumlah kasus
- `--top-k N` → jumlah referensi retrieval
- `--query-delay-seconds X` → jeda antar request API
- `--deepeval-delay-seconds X` → jeda antar kasus DeepEval
- `--eval-model <model>` → model evaluator utama
- `--eval-model-fallbacks <m1,m2,...>` → fallback evaluator
- `--local-metrics-only` → tanpa evaluator eksternal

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
