# claude.MD — Dokumen Landasan Pengembangan Sistem Tanya Jawab Al-Qur'an (RAG)

> **Judul Penelitian:** Implementasi Retrieval Augmented Generation untuk Sistem Tanya Jawab Al-Qur'an Berbasis Similarity Search  
> **Peneliti:** Muhammad Rezka Al Maghribi — NIM. 2210511086  
> **Institusi:** Fakultas Ilmu Komputer, Universitas Pembangunan Nasional 'Veteran' Jakarta  
> **Status Dokumen:** v2.10 — **SOURCE OF TRUTH UTAMA** — Terkonsolidasi & Sinkron dengan implementasi terkini  
> **Terakhir Diperbarui:** April 2026

---

## 📑 Daftar Isi
1. [BRD — Business Requirements Document](#brd)
2. [PRD — Product Requirements Document](#prd)
3. [TRD — Technical Requirements Document](#trd)
4. [Metodologi Penelitian (Bab 3)](#metodologi)
5. [Daftar Pustaka & Dokumentasi Resmi](#daftar-pustaka)
6. [Aturan Wajib Pengembangan](#aturan-pengembangan)
7. [Status Implementasi Fase A-H](#status-fase)
8. [Checklist Kesiapan Sidang](#checklist)

---

<a name="brd"></a>
# 🎯 BAGIAN 1 — BRD (Business Requirements Document)

### 1.1 Masalah & Justifikasi
Model LLM generatif rentan terhadap halusinasi (extrinsic hallucination) pada domain keagamaan. Sistem ini menerapkan RAG berbasis retrieval + score gate + strict grounding untuk menekan risiko jawaban tidak faktual.

### 1.2 Tujuan Bisnis
- B-01: Menyediakan Q&A Al-Qur'an yang kredibel dan dapat dilacak ke data rujukan.
- B-02: Menekan halusinasi jawaban, khususnya pada follow-up dan rangkuman percakapan.
- B-03: Menyediakan UX chat aman dan stabil (Firebase Auth + rate limiting + session guard).

---

<a name="prd"></a>
# 📱 BAGIAN 2 — PRD (Product Requirements Document)

### 2.1 Fitur Utama (Aktual)
- F-01 Autentikasi: Google OAuth & Email/Password via Firebase.
- F-02 Chat Interface: Rendering markdown + dukungan teks Arab.
- F-03 Streaming Response: SSE token-by-token via endpoint tunggal `/api/ask/stream`.
- F-04 Manajemen Sesi: Riwayat multi-session melalui Cloud Firestore.
- F-05 Grounding Adaptif: Referensi user-facing tidak global, disesuaikan intent.
- F-06 Session Guard: Batas kapasitas sesi 9000 karakter dengan pesan limit khusus.
- F-07 Reference UX: Referensi ditampilkan melalui popup modal/disclose (bukan inline expand/collapse).
- F-08 Identity Mode: Query identitas sistem dijawab ringkas, faktual, tanpa memaksa referensi ayat.

---

<a name="trd"></a>
# 🛠️ BAGIAN 3 — TRD (Technical Requirements Document)

### 3.1 Stack Teknologi Terverifikasi
- Backend: FastAPI (async-native), Pydantic v2, LangChain (LLM orchestration).
- Frontend: Flutter (MVVM), Provider.
- AI Models: Gemini 2.5 Flash (primary), Gemini 2.0 Flash (fallback).
- Vector DB: Qdrant (dense retrieval, cosine similarity).
- Embeddings: `intfloat/multilingual-e5-base` (dense).
- Infrastruktur: Docker Compose, Firebase Admin SDK.

### 3.2 Kebijakan Teknis Inti (Aktual)
- Endpoint API utama: **hanya** `POST /api/ask/stream`.
- Summary mode: `conversation_summary` bersifat **history-only** (tanpa retrieval ayat baru).
- Reference policy adaptif:
- metadata/identitas/small-talk domain-safe: `REF_COUNT=0` jika user tidak minta rujukan.
- ayat spesifik: `REF_COUNT=1`.
- tematik/tafsir/kisah: `REF_COUNT=2-3` (user-facing), internal retrieval tetap overfetch.
- Session policy: `RAG_SESSION_CHAR_BUDGET=9000` + error code `session_budget_exceeded`.
- Follow-up policy: follow-up dipisah dari body jawaban di frontend.
- Metric policy: payload referensi hanya memakai `skor_kemiripan` sebagai skor canonical berbasis dense cosine.

---

<a name="metodologi"></a>
# 🔬 BAGIAN 4 — METODOLOGI PENELITIAN (BAB 3)

### 4.1 Tahapan Waterfall
1. Analisis kebutuhan dan risiko halusinasi domain Al-Qur'an.
2. Desain arsitektur backend streaming + frontend chat MVVM.
3. Implementasi retrieval, grounding guardrail, dan UX chat.
4. Verifikasi berlapis (fungsional, regresi, evaluasi kualitas RAG).

### 4.2 Strategi Teknis Data & Retrieval
- Structural chunking per ayat untuk menjaga keterlacakan.
- Deduplikasi surah:ayat pada retrieval pipeline.
- Score gate sebelum generation untuk menekan jawaban out-of-scope.
- Query refinement terkendali saat relevansi awal rendah.

---

<a name="daftar-pustaka"></a>
# 📚 BAGIAN 5 — DAFTAR PUSTAKA & DOKUMENTASI RESMI

| Teknologi | Dokumentasi Resmi |
| :--- | :--- |
| FastAPI | [fastapi.tiangolo.com](https://fastapi.tiangolo.com/) |
| Flutter | [docs.flutter.dev](https://docs.flutter.dev/) |
| LangChain | [python.langchain.com](https://python.langchain.com/) |
| Gemini AI | [ai.google.dev/docs](https://ai.google.dev/docs) |
| Qdrant | [qdrant.tech/documentation](https://qdrant.tech/documentation/) |
| Ragas | [docs.ragas.io](https://docs.ragas.io/en/stable/) |
| Firebase | [firebase.google.com/docs](https://firebase.google.com/docs) |
| Pydantic v2 | [docs.pydantic.dev](https://docs.pydantic.dev/) |
| SlowAPI | [slowapi.readthedocs.io](https://slowapi.readthedocs.io/) |
| Sentence Transformers | [sbert.net](https://www.sbert.net/) |
| Anthropic Prompting | [docs.anthropic.com](https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering) |
| Google Vertex AI Grounding | [cloud.google.com/vertex-ai/docs/generative-ai/grounding](https://cloud.google.com/vertex-ai/docs/generative-ai/grounding) |
| OpenAI RAG Guide | [platform.openai.com/docs/guides/optimizing-rag](https://platform.openai.com/docs/guides/optimizing-rag) |

---

<a name="aturan-pengembangan"></a>
# 🛠️ BAGIAN 6 — ATURAN WAJIB PENGEMBANGAN

1. Seluruh perubahan wajib mengikuti dokumentasi resmi dan kebijakan sistem aktif.
2. Dilarang menambah hardcoded list panjang sebagai solusi utama anti-halusinasi.
3. Grounding harus adaptif, bukan global, dengan fallback refusal jujur bila data tidak tersedia.
4. Jangan mengembalikan endpoint lama `/api/ask`; API aktif tunggal adalah `/api/ask/stream`.
5. Migrasi metric legacy harus aman (compat terlebih dulu, removal bertahap).

---

<a name="status-fase"></a>
# 🧩 BAGIAN 7 — STATUS IMPLEMENTASI FASE A-H (Aktual)

- Fase A: Baseline & guardrail non-regresi terdokumentasi.
- Fase B: Summary intent + summary history-only + validator klaim summary terhadap history aktif.
- Fase C: Resolver grounding adaptif 0/1/2-3 sesuai intent.
- Fase D: Session limit 9000 + pesan khusus + sinkronisasi frontend-backend (`session_total_chars`).
- Fase E: Referensi popup modal/disclose + pemisahan follow-up dari body jawaban.
- Fase F: Intent identitas sistem + respons identitas/fungsi/cakupan/batasan.
- Fase G: Cleanup metric legacy selesai; field `skor_rrf` dan skor referensi redundan dihapus dari payload runtime.
- Fase H: Release gate akhir menunggu verifikasi runtime penuh (jika smoke/regression dijalankan).

---

<a name="checklist"></a>
# ✅ BAGIAN 8 — CHECKLIST KESIAPAN SIDANG

- [x] Endpoint utama tunggal `/api/ask/stream`.
- [x] Summary history-only aktif.
- [x] Grounding adaptif 0/1/2-3 aktif.
- [x] Session budget 9000 + pesan limit khusus.
- [x] Referensi via popup modal/disclose.
- [x] Intent identitas sistem aktif.
- [x] Terminologi metric runtime selaras dense/cosine dengan satu skor canonical per referensi (`skor_kemiripan`).
- [ ] Verifikasi runtime akhir lintas backend/frontend (sesuai jadwal pengujian).

---
Dokumen ini adalah Source of Truth (SOT) tunggal dan harus dijaga sinkron dengan implementasi kode aktif.
