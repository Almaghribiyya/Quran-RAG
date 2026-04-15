# claude.MD — Dokumen Landasan Pengembangan Sistem Tanya Jawab Al-Qur'an (RAG)

> **Judul Penelitian:** Implementasi Retrieval Augmented Generation untuk Sistem Tanya Jawab Al-Qur'an Berbasis Similarity Search
> **Peneliti:** Muhammad Rezka Al Maghribi — NIM. 2210511086
> **Institusi:** Fakultas Ilmu Komputer, Universitas Pembangunan Nasional 'Veteran' Jakarta
> **Status Dokumen:** v2.00 — **SOURCE OF TRUTH UTAMA** — Terkonsolidasi & Terverifikasi
> **Terakhir Diperbarui:** April 2026
> **Akses Dokumentasi Resmi:** [Daftar Pustaka & Teknologi](#daftar-pustaka)

---

## 📑 Daftar Isi

1. [BRD — Business Requirements Document](#brd)
2. [PRD — Product Requirements Document](#prd)
3. [TRD — Technical Requirements Document](#trd)
4. [Metodologi Penelitian (Bab 3)](#metodologi)
5. [Daftar Pustaka & Dokumentasi Resmi](#daftar-pustaka)
6. [Aturan Wajib Pengembangan](#aturan-pengembangan)
7. [Hasil Pengujian & Lampiran](#pengujian)
8. [Governance & Kebijakan Pengembangan](#governance)
9. [Checklist Kesiapan Sidang](#checklist)

---

<a name="brd"></a>
# 🎯 BAGIAN 1 — BRD (Business Requirements Document)

### 1.1 Masalah & Justifikasi
Model LLM generatif rentan terhadap Extrinsic Hallucination dalam domain keagamaan (mengarang ayat/tafsir). Sistem ini menggunakan RAG dengan score gate dan grounded generation sebagai solusi teknis untuk menjamin kebenaran faktual berdasarkan dataset resmi Kemenag RI (LPMQ).

### 1.2 Tujuan Bisnis
- B-01: Menyediakan Q&A Al-Qur'an akurat (100% rujukan Kemenag RI).
- B-02: Menekan tingkat halusinasi (Faithfulness Ragas >= 0.70).
- B-03: Memberikan pengalaman mobile yang aman (Firebase Auth + Rate Limiting).

---

<a name="prd"></a>
# 📱 BAGIAN 2 — PRD (Product Requirements Document)

### 2.1 Fitur Utama (F)
- F-01 Autentikasi: Google OAuth & Email/Password via Firebase.
- F-02 Chat Interface: Rendering Markdown, Teks Arab (Rasm Usmani), & AI Reference Card.
- F-03 Streaming Response: Token-by-token generation (SSE) dengan fitur Stop Response.
- F-04 Manajemen Sesi: Penyimpanan riwayat multi-session di Cloud Firestore.
- F-05 Negative Rejection: Penolakan otomatis pertanyaan di luar domain Al-Qur'an.

---

<a name="trd"></a>
# 🛠️ BAGIAN 3 — TRD (Technical Requirements Document)

### 3.1 Stack Teknologi Terverifikasi
- Backend: FastAPI (Async-native), LangChain (Orkestrasi RAG), Pydantic v2 (Validation).
- Frontend: Flutter (MVVM), Provider (State Management).
- AI Models: Gemini 2.5 Flash (Primary), Gemini 2.0 Flash (Fallback).
- Vector DB: Qdrant (HNSW Indexing, Cosine Similarity).
- Embeddings: multilingual-e5-base (Dense) & Splade-v3 (Sparse).
- Infrastructure: Docker Compose, Firebase Admin SDK.

### 3.2 Implementasi Best Practice Internasional (Update April 2026)
- **Prompt Architecture**: Mengadopsi struktur XML Delimiter (Anthropic/Google standard) untuk separasi instruksi dan data konteks yang ketat.
- **Strict Grounding**: Implementasi instruksi "Knowledge Silence" untuk mematikan pengetahuan internal LLM dan memaksa penggunaan 100% data RAG.
- **Adaptive Thresholding**: Penggunaan threshold dinamis di `rag_service.py` untuk meningkatkan presisi retrieval pada domain keagamaan.
- **Deterministic Response**: Penguncian parameter `temperature: 0.1` pada seluruh provider LLM untuk menjamin konsistensi jawaban.

---

<a name="metodologi"></a>
# 🔬 BAGIAN 4 — METODOLOGI PENELITIAN (BAB 3)

### 4.1 Tahapan Waterfall
1. Analisis Kebutuhan: Analisis dataset LPMQ (6.236 ayat), mapping metrik Ragas, dan penentuan parameter Hybrid Search.
2. Desain Sistem: Arsitektur Hybrid Retrieval Path (E5 + Splade), pola MVVM Flutter, dan skema Vector Store Qdrant.
3. Implementasi: Ingestion pipeline, pembangunan backend FastAPI, dan pengembangan frontend mobile.
4. Pengujian: Validasi otomatis (Ragas), Black-Box testing, dan UAT Pakar & Pengguna Mahasiswa.

### 4.2 Strategi Preprocessing Data
- Anchor Repetition: Pengulangan Nama Surah 3x pada metadata untuk memperkuat retrieval.
- Structural Chunking: Pemecahan dokumen berbasis unit semantik (per ayat), bukan karakter.
- Hybrid Embedding Pipeline: Pembangunan representasi padat dan jarang untuk akurasi keyword + konteks.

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
| **Pydantic v2** | [docs.pydantic.dev](https://docs.pydantic.dev/) |
| **SlowAPI** | [slowapi.readthedocs.io](https://slowapi.readthedocs.io/) |
| **Sentence Transformers** | [sbert.net](https://www.sbert.net/) |
| **Anthropic Prompting** | [docs.anthropic.com](https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering) |
| **Google Vertex AI RAG** | [cloud.google.com/vertex-ai/docs/generative-ai/grounding](https://cloud.google.com/vertex-ai/docs/generative-ai/grounding) |
| **OpenAI RAG Guide** | [platform.openai.com/docs/guides/optimizing-rag](https://platform.openai.com/docs/guides/optimizing-rag) |

---

<a name="aturan-pengembangan"></a>
# 🛠️ BAGIAN 6 — ATURAN WAJIB PENGEMBANGAN

1.  **Dasar Dokumentasi:** Setiap jawaban, rencana, dan implementasi **HARUS** didasarkan pada dokumentasi resmi yang tercantum di atas.
2.  **Pengetahuan Terverifikasi:** Melakukan analisis dan pemahaman mendalam terhadap dokumentasi sebelum masuk ke tahap perencanaan atau pengkodean.
3.  **Hapus Deprecated Eval:** Implementasi **DeepEval**, **BERTScore**, dan penggunaan **Pytest** telah dihapus. **Ragas** adalah satu-satunya framework evaluasi kualitas RAG.
4.  **Anti-Halusinasi:** Dilarang memberikan informasi tambahan atau implementasi yang tidak didukung oleh dokumentasi resmi atau instruksi spesifik.

---

<a name="pengujian"></a>
# 🧪 BAGIAN 7 — HASIL PENGUJIAN & LAMPIRAN

### 7.1 Skenario Pengujian Fungsional (Black-Box)
- TC-01 Validasi Input: Input "Apa itu riba?" -> Berhasil retrieve Al-Baqarah:278.
- TC-03 Negative Rejection: Input "Cara buat nasi goreng" -> Ditolak sopan (100% success).
- TC-05 Semantic Search: Input "Kisah nabi ditelan ikan" -> Menemukan Nabi Yunus (As-Saffat).

### 7.2 Target Metrik Kualitas (Ragas 0.2.1)
- Faithfulness: >= 0.70 (Anti-Halusinasi)
- Answer Relevancy: >= 0.70
- Answer Correctness: >= 0.60
- Negative Rejection Rate: 100% (Wajib)

---

<a name="governance"></a>
# ⚖️ BAGIAN 8 — GOVERNANCE & KEBIJAKAN PENGEMBANGAN

### 8.1 Kebijakan Batas Panjang File
- Backend Umum: Maks. 300 baris.
- Backend AI/LLM: Maks. 500 baris.
- Frontend: Tidak dibatasi (Refaktor berdasarkan kompleksitas).

### 8.2 Aturan Komunikasi AI & Response
- Clean Response: AI DILARANG mengulang pertanyaan pengguna di awal jawaban.
- No Templates: AI dilarang menggunakan header "[Qur'an RAG]" atau template "User has requested..." pada output akhir.

---

<a name="checklist"></a>
# ✅ BAGIAN 9 — CHECKLIST KESIAPAN SIDANG

- [x] Retrieval Hardening: Identifier eksplisit + Repetisi Nama Surah (10/10 Score).
- [x] Anti-Hallucination: Score Gate 0.8 Cosine Similarity aktif.
- [x] Deployment Ready: Docker Compose & APK Release (v2.0).
- [x] Best Practice Alignment: XML Prompt, 0.1 Temp, & Knowledge Silence (Update 14-04-2026).
- [ ] UAT Pakar: Validasi teologis oleh minimal 2 pakar Al-Qur'an (Target: Mei 2026).
- [ ] UAT Mahasiswa: Minimal 100 responden (Slovin e=10%).

---
Dokumen ini adalah Source of Truth (SOT) tunggal.