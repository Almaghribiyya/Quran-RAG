# Evaluasi RAGAS Lite Sistem Tanya Jawab Al-Qur'an

Modul ini dipakai untuk evaluasi RAGAS yang ringan dan fokus pada inti logika sistem tanya jawab.

WHY:
- Menjaga satu jalur evaluasi RAGAS yang cepat, stabil, dan lebih mudah diaudit.

WARNING:
- Jangan ubah kontrak SSE endpoint `/api/ask/stream` tanpa sinkronisasi evaluator.
- Default runner hanya mengambil subset kecil kasus inti agar tidak memakan waktu lama.

Referensi utama:
- `apps/evaluation/eval_runner.py`
- `apps/evaluation/eval_core/pipeline.py`
- `apps/evaluation/eval_core/metrics.py`
- Dokumentasi resmi RAGAS:
  - `https://docs.ragas.io/en/latest/references/evaluate/`
  - `https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/faithfulness/`
  - `https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/answer_relevance/`
  - `https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/context_precision/`

## Ringkasan Arsitektur

Eksekusi utama:
- `eval_runner.py` -> entrypoint evaluasi RAGAS lite

Catatan arsitektur:
- Backend target memakai endpoint tunggal: `/api/ask/stream` (SSE).
- Runner mengambil jawaban live dari backend lalu membangun dataset RAGAS dengan kolom `question`, `answer`, `contexts`, dan `ground_truth`.
- Tiga metrik inti yang dievaluasi adalah `faithfulness`, `answer_relevancy`, dan `context_precision`.

## Prasyarat

1. Backend aktif dan dapat diakses.
2. Qdrant sudah berisi data.
3. Python 3.10+.
4. Dependency evaluator terpasang (`requirements.txt`).
5. (Opsional) kredensial auth Firebase atau `EVAL_BEARER_TOKEN` bila endpoint butuh otorisasi.

## Instalasi

```bash
cd apps/evaluation
pip install -r requirements.txt
```

## Menjalankan Evaluasi

```bash
python eval_runner.py
```

Konfigurasi dijalankan melalui environment variable dengan prefix `EVAL_`, misalnya:
- `EVAL_TARGET_API_URL`
- `EVAL_DATASET_PATH`
- `EVAL_MAX_POSITIVE_CASES`

Default ringan:
- `EVAL_MAX_POSITIVE_CASES=6`
- `EVAL_API_CONCURRENCY=1`
- `EVAL_FETCH_RETRY_ATTEMPTS=2`
- `EVAL_METRIC_REPAIR_ENABLED=false``

## Dataset

Dataset aktif tunggal:
- `apps/evaluation/eval_dataset.json`

Catatan:
- Dataset ini memuat skenario RAGAS dan fungsional, tetapi runner default hanya memilih subset inti yang kecil.
- Subset inti diprioritaskan pada intent berikut:
1. `ask_tema`
2. `ask_ayat_spesifik`
3. `ask_tafsir_surah`
4. `ask_quran_metadata`
5. `ask_kisah`
- Minimal 1 kasus follow-up tetap dipertahankan agar alur percakapan multi-turn ikut teruji.

Cakupan metrik inti RAGAS:
- `faithfulness` memeriksa apakah jawaban benar-benar didukung konteks.
- `answer_relevancy` memeriksa apakah jawaban memang menjawab pertanyaan.
- `context_precision` memeriksa apakah chunk konteks relevan ditempatkan secara tepat.

Format kasus:

```json
{
  "id": 26,
  "kategori": "akidah",
  "topik": "Surga dan Neraka",
  "eval_mode": "ragas",
  "intent_target": "ask_tema",
  "requires_history": false,
  "pertanyaan": "Bagaimana Al-Qur'an menggambarkan surga?",
  "top_k": 3,
  "riwayat_percakapan": [],
  "jawaban_referensi": "Al-Qur'an menggambarkan surga sebagai ...",
  "should_answer": true
}
```

Catatan:
- Gunakan `eval_mode=functional` untuk skenario non-RAGAS (identity, summary, metadata, refusal).
- Untuk skenario follow-up, isi `riwayat_percakapan` agar evaluasi mencerminkan multi-turn terbaru.

## Struktur Output

Output disimpan di `apps/evaluation/results/` dengan nama file:

```text
ragas_lite_<timestamp>.csv
```

## Kebijakan Konsistensi Dokumen

- Jika kontrak runner berubah, update wajib pada:
1. `eval_runner.py`
2. `README.md` ini
