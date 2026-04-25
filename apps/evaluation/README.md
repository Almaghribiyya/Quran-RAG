# Evaluasi Performa Sistem Tanya Jawab Al-Qur'an (RAGAS Only)

Modul ini dipakai untuk evaluasi end-to-end kualitas jawaban sistem RAG Al-Qur'an.
Status terbaru: evaluasi aktif hanya menggunakan RAGAS.

WHY:
- Menjaga satu jalur evaluasi aktif agar operasional sederhana, konsisten, dan mudah diaudit.

WARNING:
- Jangan menambah metrik non-RAGAS di dokumentasi tanpa implementasi nyata di kode.
- Jangan ubah kontrak SSE endpoint `/api/ask/stream` tanpa sinkronisasi evaluator.

Referensi utama:
- `apps/evaluation/eval_runner.py`
- `apps/evaluation/eval_core/pipeline.py`
- `apps/evaluation/eval_core/metrics.py`

## Ringkasan Arsitektur

Eksekusi utama:
- `eval_runner.py` -> entrypoint evaluasi

Modul internal:
- `eval_core/pipeline.py` -> orkestrasi evaluasi RAGAS
- `eval_core/metrics.py` -> inisialisasi metrik RAGAS
- `eval_core/constants.py` -> konfigurasi evaluator

Catatan arsitektur:
- Backend target memakai endpoint tunggal: `/api/ask/stream` (SSE).
- Evaluator melakukan parsing event SSE (`referensi`, `token`, `complete`) secara internal.
- Tidak ada endpoint fallback lama `/api/ask` di pipeline evaluasi.

## Metrik yang Dipakai Saat Ini

Sesuai implementasi aktif di `eval_core/metrics.py`, metrik yang dipakai adalah:

| Metrik | Sumber | Fungsi |
|---|---|---|
| `faithfulness` | RAGAS | Mengukur kesetiaan jawaban terhadap konteks retrieval |
| `answer_relevancy` | RAGAS | Mengukur relevansi jawaban terhadap pertanyaan |
| `context_precision` | RAGAS | Mengukur ketepatan konteks yang diambil retrieval |

Catatan:
- Metrik di luar RAGAS tidak menjadi bagian evaluasi aktif pada workspace ini.
- Pemilihan 3 metrik ini diutamakan untuk domain high-stakes: setia pada bukti, relevan ke pertanyaan, dan presisi retrieval.

## Prasyarat

1. Backend aktif dan dapat diakses.
2. Qdrant sudah berisi data.
3. Python 3.10+.
4. Dependency evaluator terpasang (`requirements.txt`).
5. API key evaluator tersedia sesuai provider:
- Groq: `EVAL_GROQ_API_KEY` atau `GROQ_API_KEY`
- Gemini: `EVAL_GEMINI_API_KEY` atau `GEMINI_API_KEY`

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
- `EVAL_LLM_PROVIDER` (`groq`/`gemini`)
- `EVAL_LLM_MODEL`
- `EVAL_DATASET_PATH`
- `EVAL_MAX_POSITIVE_CASES`
- `EVAL_EXPECTED_RAGAS_CASES`

Default terbaru:
- `EVAL_MAX_POSITIVE_CASES=0` (full-run semua kasus RAGAS eligible)
- `EVAL_EXPECTED_RAGAS_CASES=10` (guardrail jumlah kasus full-run)
- Evaluator default: `gemini-2.5-flash`

## Dataset

Dataset aktif tunggal:
- `apps/evaluation/eval_dataset.json`

Catatan:
- Dataset ini sudah menggabungkan skenario RAGAS + skenario fungsional terbaru.
- Runner RAGAS hanya memproses kasus dengan:
1. `should_answer=true`
2. `eval_mode=ragas`
3. `intent_target` terisi (untuk validasi cakupan skenario inti)
4. Minimal 2 kasus `requires_history=true` (follow-up ambigu)

Cakupan inti yang wajib ada pada kasus `eval_mode=ragas`:
- `ask_tema`
- `ask_ayat_spesifik`
- `ask_tafsir_surah`
- `ask_kisah`
- `ask_quran_metadata`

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
ragas_full_<timestamp>.csv
```

## Kebijakan Konsistensi Dokumen

- Jika metrik aktif berubah, update wajib pada:
1. `eval_core/metrics.py`
2. `README.md` ini
3. Lampiran/dokumen penelitian yang menyebut metrik evaluasi

- Dokumentasi tidak boleh menyebut metrik yang tidak dipakai runtime.
