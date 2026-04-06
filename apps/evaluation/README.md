# Evaluasi Performa Sistem Tanya Jawab Al-Qur'an

Modul evaluasi end-to-end untuk mengukur performa Sistem Tanya Jawab
Al-Qur'an berbasis Retrieval-Augmented Generation (RAG).

## Arsitektur Modul Evaluasi (Terbaru)

Eksekusi utama tetap melalui `run_evaluation.py`, dengan struktur internal modular:

- `eval_core/pipeline.py` → orkestrasi alur CLI evaluasi
- `eval_core/api_client.py` → health check backend + query semua kasus
- `eval_core/metrics.py` → DeepEval, BERTScore, Negative Rejection
- `eval_core/reporting.py` → ringkasan terminal + ekspor CSV
- `eval_core/utils.py` + `eval_core/constants.py` → util env/model dan konstanta

Tujuan pemecahan ini: menjaga maintainability dan mematuhi kebijakan batas panjang file di `claude.MD` Bagian 7.5.

## Metrik Evaluasi

| Metrik | Library | Deskripsi |
|--------|---------|-----------|
| Faithfulness | DeepEval | Apakah jawaban benar-benar *grounded* pada konteks retrieval? |
| Answer Relevancy | DeepEval | Apakah jawaban relevan dengan pertanyaan pengguna? |
| BERTScore (P/R/F1) | bert-score | Kemiripan semantik jawaban sistem vs. jawaban referensi |
| Negative Rejection | Custom | Akurasi penolakan pertanyaan yang tidak terkait Al-Qur'an |

## Konteks Efisiensi Retrieval (Terbaru)

Backend saat ini mendukung hybrid retrieval ringan yang tetap bounded:
- Dense retrieval (`multilingual-e5-base`) sebagai jalur utama.
- BM25 hanya untuk rerank kandidat dense terbatas (bukan full-corpus search).
- Score gate tetap memakai dense top score untuk menjaga guardrail faithfulness.

Env terkait di backend:
- `HYBRID_BM25_ENABLED`
- `HYBRID_BM25_ALPHA`
- `HYBRID_BM25_CANDIDATE_POOL`

## Prasyarat

1. Backend API sudah berjalan (Qdrant + FastAPI)
2. Qdrant sudah terisi data ayat (jalankan data pipeline)
3. Python 3.10+
4. API key evaluator DeepEval di environment:
  - Gemini: `GEMINI_API_KEY`
  - Groq/open-source via LiteLLM: `GROQ_API_KEY`

## Instalasi

```bash
cd apps/evaluation
pip install -r requirements.txt
```

## Penggunaan

### UAT Semi-Otomatis (Konsistensi, Sitasi, Tone)

Gunakan skrip berikut untuk menjalankan pertanyaan yang sama beberapa kali,
menghasilkan indikator konsistensi otomatis, dan menyiapkan kolom checklist manual evaluator:

```bash
python run_uat_semi_automated.py \
  --api-url http://localhost:8000 \
  --runs-per-question 2 \
  --top-k 3
```

Output CSV akan disimpan di `apps/evaluation/results/uat_semi_automated_*.csv`
dengan kolom:
- `text_consistency_ratio`
- `reference_consistency_jaccard`
- `rejection_consistent`
- `manual_faithfulness_check`
- `manual_tone_check`
- `manual_relevancy_check`
- `manual_notes`

Jika ingin kasus kustom, gunakan `--cases-file`:

```bash
python run_uat_semi_automated.py --cases-file path/to/uat_cases.json
```

Format `uat_cases.json`:

```json
[
  {
    "case_id": "UAT-CUSTOM-01",
    "scenario": "Konsistensi Jawaban",
    "question": "Apa hukum riba menurut Al-Qur'an?"
  }
]
```

### Ringkasan sidang otomatis dari artefak terbaru

Untuk merangkum 1-2 hasil uji terbaru menjadi tabel siap presentasi:

```bash
python generate_sidang_summary.py
```

Output default:
- `docs/reports/ringkasan_sidang_terkonsolidasi.md`

Opsional:

```bash
python generate_sidang_summary.py \
  --results-dir apps/evaluation/results \
  --output docs/reports/ringkasan_sidang_terkonsolidasi.md
```

### Evaluasi lengkap (DeepEval + BERTScore + Rejection)

```bash
python run_evaluation.py --api-url http://localhost:8000
```

### Hanya BERTScore + Rejection (tanpa DeepEval)

```bash
python run_evaluation.py --skip-deepeval

# mode cepat hemat token
python run_evaluation.py \
  --skip-deepeval \
  --dataset apps/evaluation/eval_dataset_quick_dev.json \
  --top-k 1 \
  --max-cases 2
```

### Hanya DeepEval + Rejection (tanpa BERTScore)

```bash
python run_evaluation.py --skip-bertscore
```

### Mode anti-limit token (Faithfulness/Relevancy lokal + BERTScore + Rejection)

Jika evaluator eksternal sering terkena limit/quota, gunakan mode lokal berikut:

```bash
python run_evaluation.py \
  --api-url http://127.0.0.1:8003 \
  --local-metrics-only
```

Mode ini menghitung:
- `Faithfulness (Local Proxy)`
- `Answer Relevancy (Local Proxy)`
- `BERTScore`
- `Negative Rejection`

Sehingga semua metrik inti tetap terisi tanpa ketergantungan token evaluator eksternal.

### Dengan autentikasi Firebase

```bash
python run_evaluation.py --auth-token YOUR_FIREBASE_TOKEN
```

### Evaluasi A/B dua varian backend

Gunakan skrip `run_ab_evaluation.py` untuk membandingkan dua varian (misalnya baseline vs prompt baru):

```bash
python run_ab_evaluation.py \
  --api-url-a http://127.0.0.1:8001 \
  --api-url-b http://127.0.0.1:8002 \
  --label-a baseline \
  --label-b candidate
```

Jika kedua varian memakai auth aktif, gunakan token terpisah bila perlu:

```bash
python run_ab_evaluation.py \
  --api-url-a https://api-a.example.com \
  --api-url-b https://api-b.example.com \
  --auth-token-a TOKEN_A \
  --auth-token-b TOKEN_B
```

Mode cepat (operasional) tanpa DeepEval/BERTScore:

```bash
python run_ab_evaluation.py \
  --api-url-a http://127.0.0.1:8001 \
  --api-url-b http://127.0.0.1:8002 \
  --label-a baseline \
  --label-b candidate \
  --skip-deepeval --skip-bertscore
```

Contoh A/B nyata pasca-optimasi prompt-konteks (31-03-2026):
- `baseline_long_context` (port `8002`): konteks longgar via env
  - `RAG_MAX_CONTEXT_TOTAL_CHARS=20000`
  - `RAG_MAX_TAFSIR_TAHLILI_CHARS=4000`
  - `RAG_MAX_TAFSIR_TAHLILI_COMPACT_CHARS=1600`
  - `RAG_MAX_HISTORY_ITEM_CHARS=1200`
- `candidate_compact` (port `8001`): default compact (hasil optimasi terbaru)

Ringkasan hasil uji cepat A/B:
- Success rate: `100%` vs `100%`
- Negative Rejection: `100%` vs `100%`
- Rata-rata response time:
  - baseline_long_context: `22.5760s`
  - candidate_compact: `16.8270s`
  - pemenang latensi: **candidate_compact**

Artefak:
- `apps/evaluation/results/ab_baseline_long_context/hasil_evaluasi_20260331_232723.csv`
- `apps/evaluation/results/ab_candidate_compact/hasil_evaluasi_20260331_233012.csv`
- `apps/evaluation/results/ab_summary_20260331_233012.csv`

Eksekusi ulang terbaru (01-04-2026, `--skip-deepeval` dengan BERTScore aktif):
- `BERTScore F1`:
  - baseline_long_context: `0.6554`
  - candidate_compact: `0.6613`
  - pemenang: **candidate_compact**
- `Avg Response Time`:
  - baseline_long_context: `20.9000s`
  - candidate_compact: `13.5950s`
  - pemenang: **candidate_compact**
- `Negative Rejection`: `100%` vs `100%`

Artefak eksekusi ulang:
- `apps/evaluation/results/ab_baseline_long_context/hasil_evaluasi_20260401_114615.csv`
- `apps/evaluation/results/ab_baseline_long_context/bertscore_detail_20260401_114615.csv`
- `apps/evaluation/results/ab_candidate_compact/hasil_evaluasi_20260401_114843.csv`
- `apps/evaluation/results/ab_candidate_compact/bertscore_detail_20260401_114843.csv`
- `apps/evaluation/results/ab_summary_20260401_114843.csv`

Catatan:
- DeepEval pada eksekusi penuh masih tidak stabil karena kombinasi `rate_limit_exceeded` dan `json_validate_failed` pada evaluator LLM, sehingga untuk keputusan operasional cepat dipakai eksekusi ulang A/B dengan `--skip-deepeval`.

Update eksekusi penuh A/B (01-04-2026, DeepEval + BERTScore aktif):
- Ringkasan teknis:
  - DeepEval berhasil dieksekusi, tetapi skor tidak reliabel (`Faithfulness=0.0000`, `Answer Relevancy=0.0000`) karena evaluator terkena limit TPD berkali-kali.
  - BERTScore F1:
    - baseline_long_context: `0.6660`
    - candidate_compact: `0.6579`
  - Latensi rata-rata:
    - baseline_long_context: `20.3650s`
    - candidate_compact: `10.2500s`
  - Negative Rejection: `100%` vs `100%`.

Artefak eksekusi penuh:
- `apps/evaluation/results/ab_baseline_long_context/hasil_evaluasi_20260401_121131.csv`
- `apps/evaluation/results/ab_baseline_long_context/deepeval_detail_20260401_121131.csv`
- `apps/evaluation/results/ab_baseline_long_context/bertscore_detail_20260401_121131.csv`
- `apps/evaluation/results/ab_candidate_compact/hasil_evaluasi_20260401_121358.csv`
- `apps/evaluation/results/ab_candidate_compact/deepeval_detail_20260401_121358.csv`
- `apps/evaluation/results/ab_candidate_compact/bertscore_detail_20260401_121358.csv`
- `apps/evaluation/results/ab_summary_20260401_121358.csv`

Uji pembuktian throttling terbaru (01-04-2026, subset + delay anti-kuota):
- Tujuan: memvalidasi bahwa kontrol baru di `run_ab_evaluation.py` bekerja end-to-end saat evaluator sedang tertekan kuota.
- Parameter uji:
  - `--max-cases 4`
  - `--max-positive-deepeval 2`
  - `--query-delay-seconds 0.5`
  - `--deepeval-delay-seconds 2`
- Ringkasan hasil:
  - `BERTScore F1`:
    - baseline_long_context: `0.6540`
    - candidate_compact: `0.6688`
    - pemenang: **candidate_compact**
  - `Avg Response Time`:
    - baseline_long_context: `26.6900s`
    - candidate_compact: `9.6675s`
    - pemenang: **candidate_compact**
  - `Success Rate`: `100%` vs `100%`
  - DeepEval tetap tidak reliabel (`rate_limit_exceeded`/TPD), sehingga skor `Faithfulness` dan `Answer Relevancy` pada run ini bernilai `0.0`.
  - `Negative Rejection` ditandai `N/A` pada run ini karena subset `--max-cases 4` tidak mencakup kasus negatif (run ini bukan quality gate final).

Artefak proof run throttled:
- `apps/evaluation/results/ab_baseline_long_context/hasil_evaluasi_20260401_123130.csv`
- `apps/evaluation/results/ab_candidate_compact/hasil_evaluasi_20260401_123149.csv`
- `apps/evaluation/results/ab_candidate_compact/deepeval_detail_20260401_123149.csv`
- `apps/evaluation/results/ab_candidate_compact/bertscore_detail_20260401_123149.csv`
- `apps/evaluation/results/ab_summary_20260401_123149.csv`

Rerun operasional sesudah proof throttled (01-04-2026, `--skip-deepeval` + `--query-delay-seconds 0.5`):
- `BERTScore F1`:
  - baseline_long_context: `0.6537`
  - candidate_compact: `0.6656`
  - pemenang: **candidate_compact**
- `Avg Response Time`:
  - baseline_long_context: `20.4900s`
  - candidate_compact: `13.2160s`
  - pemenang: **candidate_compact**
- `Negative Rejection`: `100%` vs `100%`
- `Success Rate`: `100%` vs `100%`

Artefak rerun operasional terbaru:
- `apps/evaluation/results/ab_baseline_long_context/hasil_evaluasi_20260401_123923.csv`
- `apps/evaluation/results/ab_baseline_long_context/bertscore_detail_20260401_123923.csv`
- `apps/evaluation/results/ab_candidate_compact/hasil_evaluasi_20260401_124148.csv`
- `apps/evaluation/results/ab_candidate_compact/bertscore_detail_20260401_124148.csv`
- `apps/evaluation/results/ab_summary_20260401_124148.csv`

### Menggunakan model evaluator tertentu

```bash
python run_evaluation.py --eval-model gemini/gemini-2.0-flash
```

Contoh evaluator open-source (via Groq):

```bash
python run_evaluation.py --eval-model groq/llama-3.1-8b-instant
```

Contoh fallback evaluator berantai (model open-source):

```bash
python run_evaluation.py --eval-model groq/llama-3.1-8b-instant --eval-model-fallbacks "groq/llama-3.3-70b-versatile,groq/qwen/qwen3-32b,groq/openai/gpt-oss-120b"
```

Jika model pertama gagal atau menghasilkan skor DeepEval tidak valid (`N/A` dominan), pipeline akan otomatis mencoba model fallback berikutnya.

> **Warning:** free-tier API (Gemini/Groq) dapat terkena `429 RESOURCE_EXHAUSTED`.
> Jika ini terjadi, jalankan ulang dengan `--skip-deepeval` untuk tetap
> memperoleh baseline BERTScore + Negative Rejection.

> **Catatan:** Jika `AUTH_ENABLED=true` di backend, nonaktifkan sementara
> di file `.env` atau gunakan `--auth-token` untuk evaluasi.

## Quick Dev Mode (2 Kasus, Hemat Token)

Untuk iterasi cepat pengembangan, gunakan dataset mini:

```bash
python run_evaluation.py \
  --api-url http://127.0.0.1:8003 \
  --dataset apps/evaluation/eval_dataset_quick_dev.json \
  --top-k 1 \
  --max-cases 2 \
  --query-delay-seconds 0.5
```

Cakupan quick dataset:
- 1 kasus positif (kualitas jawaban)
- 1 kasus negatif (negative rejection)

Hasil quick dev terbaru (01-04-2026):
- BERTScore F1: `0.9476`
- Negative Rejection: `100%`
- Artefak: `apps/evaluation/results/ringkasan_metrik_20260401_130705.csv`

DeepEval quick run terbaru (01-04-2026):
- Faithfulness: `1.0000`
- Answer Relevancy: `0.6667`
- Catatan: evaluator eksternal masih fluktuatif (`rate_limit_exceeded` / `json_validate_failed`) sehingga hasil DeepEval perlu rerun saat quota stabil.
- Artefak: `apps/evaluation/results/ringkasan_metrik_20260401_131120.csv`

Update quick dev relevancy (01-04-2026, pasca-fix parsing Surah:Ayat):
- Ditambahkan fallback `Answer Relevancy (Local Proxy)` berbasis cosine embedding (`multilingual-e5-base`) saat DeepEval gagal menghasilkan skor valid.
- Hasil quick dev terbaru:
  - `Answer Relevancy (Local Proxy)`: `0.9134`
  - `Negative Rejection`: `100%`
  - Artefak: `apps/evaluation/results/ringkasan_metrik_20260401_133105.csv`

Catatan interpretasi:
- `Answer Relevancy (DeepEval)` tetap dipertahankan sebagai metrik utama LLM-as-a-judge.
- `Answer Relevancy (Local Proxy)` dipakai sebagai sinyal operasional cepat/hemat token ketika evaluator eksternal terkena quota atau error schema.

## Struktur Output

```
results/
├── hasil_evaluasi_YYYYMMDD_HHMMSS.csv     # semua hasil per kasus uji
├── deepeval_detail_YYYYMMDD_HHMMSS.csv    # skor DeepEval per kasus
├── bertscore_detail_YYYYMMDD_HHMMSS.csv   # skor BERTScore per kasus
└── ringkasan_metrik_YYYYMMDD_HHMMSS.csv   # rata-rata semua metrik

# khusus run_ab_evaluation.py
results/
├── ab_a/                                   # artefak detail varian A
├── ab_b/                                   # artefak detail varian B
└── ab_summary_YYYYMMDD_HHMMSS.csv          # ringkasan winner per metrik
```

## Dataset Evaluasi

File `eval_dataset.json` berisi **10 kasus uji** end-to-end ringkas:
- **7 pertanyaan positif** (harus dijawab) yang mencakup semua kategori utama
- **3 pertanyaan negatif** (harus ditolak) — topik non-Al-Qur'an

| Kategori | Jumlah | Deskripsi |
|----------|--------|-----------|
| Akidah | 2 | Keyakinan dan keimanan |
| Ibadah | 2 | Ibadah dan perintah Allah |
| Akhlak | 1 | Akhlak dan budi pekerti |
| Kisah | 1 | Kisah-kisah dalam Al-Qur'an |
| Hukum | 1 | Hukum dan muamalah |
| Penolakan | 3 | Pertanyaan non-Al-Qur'an |

## Interpretasi Hasil

Kebijakan interpretasi hasil yang dipakai saat ini:
- **Gate operasional tahap lanjut:** metrik utama minimal `>= 0.80` untuk melanjutkan ke validasi pakar.
- **Target domain final (teologis):** khusus `Negative Rejection` ditargetkan `100%` pada hasil final.

| Metrik | Rentang | Target Minimum |
|--------|---------|----------------|
| Faithfulness | 0.0 — 1.0 | ≥ 0.80 (gate operasional) |
| Answer Relevancy | 0.0 — 1.0 | ≥ 0.80 (gate operasional) |
| BERTScore F1 | −1.0 — 1.0 | ≥ 0.80 (gate operasional) |
| Negative Rejection | 0% — 100% | ≥ 80% (gate), target final 100% |

### Penjelasan Metrik

- **Faithfulness** mengukur apakah setiap klaim dalam jawaban LLM
  didukung oleh konteks referensi (ayat Al-Qur'an). Skor tinggi
  menunjukkan bahwa jawaban benar-benar *grounded* dan minim halusinasi.

- **Answer Relevancy** mengukur apakah jawaban menjawab pertanyaan
  pengguna secara langsung dan relevan.

- **BERTScore** mengukur kemiripan semantik antara jawaban sistem
  dengan jawaban referensi (gold standard) menggunakan embedding
  dari model bahasa pra-latih.

- **Negative Rejection Rate** mengukur persentase pertanyaan
  non-Al-Qur'an yang berhasil ditolak sistem. Untuk gate operasional
  minimal 80%, sedangkan target final domain adalah 100%.

## Menambah Kasus Uji

Untuk menambah kasus uji, edit `eval_dataset.json`:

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

Untuk kasus penolakan, kosongkan `jawaban_referensi` dan set
`should_answer` ke `false`.

## Maintainability

Standar komentar dan dokumentasi lintas proyek ada di:

- `docs/governance/commenting-guidelines.md`
- `claude.MD` (Bagian 7.5 — kebijakan batas panjang file)
- `line_length_audit.json` (laporan audit `flagged` vs `excluded`)

Gunakan panduan tersebut saat menambah komentar baru agar fokus pada
alasan desain (`why`) dan tidak menulis ulang hal yang sudah jelas dari kode.

## Catatan Hasil Terbaru (Pasca Optimasi Prompt-Konteks)

Pembaruan yang diuji:
- Kompresi konteks di `apps/backend/app/services/rag_service.py` (clipping field, bounded context, trimming riwayat).
- Penyederhanaan prompt di `apps/backend/app/services/llm_service.py` (token lebih hemat, guardrail tetap).
- Regresi unit test `apps/backend/app/tests/test_rag_service.py` lulus (`8 passed`).

Hasil smoke run terbaru:
- Run 1 (backend Docker auth aktif): `401 Unauthorized` untuk semua kasus
  - Artefak: `apps/evaluation/results/hasil_evaluasi_20260331_221747.csv`
  - Artefak: `apps/evaluation/results/ringkasan_metrik_20260331_221747.csv`
- Run 2 (backend lokal sementara `AUTH_ENABLED=false`, port `8001`):
  - Positif dijawab: `7/7`
  - Negatif ditolak: `3/3`
  - Error: `0`
  - Negative Rejection Rate: `100%`
  - Rata-rata waktu respons: `11.90 detik`
  - Artefak: `apps/evaluation/results/hasil_evaluasi_20260331_222252.csv`
  - Artefak: `apps/evaluation/results/ringkasan_metrik_20260331_222252.csv`

Catatan interpretasi:
- Hasil ini adalah **smoke run operasional** (tanpa DeepEval/BERTScore) untuk memvalidasi stabilitas alur pasca optimasi.
- Gate kualitas akhir tetap membutuhkan rerun metrik penuh (DeepEval + BERTScore) pada kondisi evaluator yang stabil.
