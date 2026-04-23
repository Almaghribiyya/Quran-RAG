# claude.MD - Landasan Pengembangan Quran RAG (Ringkas)

Judul penelitian:
Implementasi Retrieval-Augmented Generation untuk Sistem Tanya Jawab Al-Qur'an Berbasis Similarity Search.

Status dokumen:
Source of Truth (SOT) ringkas, sinkron dengan implementasi backend/frontend terbaru.

## 1. BRD (Business Requirements)
Masalah utama:
1. LLM generatif rawan halusinasi pada domain keagamaan.
2. Pengguna membutuhkan jawaban cepat tetapi tetap terlacak sumbernya.

Tujuan:
1. Menyediakan jawaban berbasis konteks Al-Qur'an yang kredibel.
2. Menekan halusinasi melalui retrieval + guardrail.
3. Menjaga stabilitas runtime (auth, rate limit, session guard).

## 2. PRD (Product Requirements)
Fitur aktif:
1. Autentikasi Firebase (token-based access).
2. Chat streaming SSE.
3. Referensi ayat user-facing.
4. Riwayat percakapan.
5. Session budget guard.
6. Mode intent khusus: identity, summary, metadata, ayat spesifik, tematik.

Kontrak endpoint:
1. Endpoint aktif tunggal: `POST /api/ask/stream`.
2. Event SSE: `referensi -> token -> complete`.

## 3. TRD (Technical Requirements)
Stack utama:
1. Backend: FastAPI, Pydantic v2, Qdrant.
2. Frontend: Flutter.
3. Auth: Firebase.
4. Evaluasi: RAGAS + smoke scenario.

Arsitektur service backend (aktual):
1. `embedding_service.py`
2. `llm_service.py`
3. `query_intent.py`
4. `rag_service.py`
5. Helper modular:
   - `surah_utils.py`
   - `llm_prompts.py`
   - `rag_helpers.py`

Kebijakan teknis aktif:
1. Field skor referensi canonical: `skor_kemiripan`.
2. Field skor legacy tidak digunakan pada payload runtime.
3. Refusal jujur untuk pertanyaan di luar domain atau konteks tidak cukup.
4. Output disanitasi agar marker internal prompt tidak bocor.
5. Batas sesi dijaga dengan `session_total_chars`.

## 4. Metodologi Ringkas (Bab 3)
Tahapan:
1. Analisis kebutuhan.
2. Desain arsitektur.
3. Implementasi backend/frontend.
4. Pengujian berlapis (unit, black-box, smoke, evaluasi semantik).

## 5. Status Implementasi Terkini
Sudah selesai:
1. Refactor modul RAG agar lebih ringkas dan maintainable.
2. Sinkronisasi endpoint tunggal `/api/ask/stream`.
3. Hardening metadata/alias dan sanitasi output.
4. Smoke suite auth SSE pada live `:8000` lulus `11/11`.
5. Perbaikan regresi multi-surah pada klasifikasi intent.

## 6. Aturan Pengembangan
1. Jangan kembalikan endpoint lama `/api/ask`.
2. Jangan menambahkan strategi usang atau hardcoded list panjang sebagai solusi utama.
3. Pertahankan grounding berbasis konteks retrieval.
4. Setiap perubahan kontrak API wajib diikuti pembaruan dokumen dan smoke suite.
5. Setiap bug yang ditemukan harus ditutup dengan regression test.

## 7. Checklist Sidang
1. Endpoint tunggal aktif dan tervalidasi.
2. Bukti smoke auth SSE tersedia.
3. Bukti evaluasi kualitas jawaban tersedia.
4. Bukti validasi teologis tersedia/tercatat statusnya.
5. Lampiran Bab 4 sinkron dengan implementasi terbaru.
