# claude.MD — Dokumen Landasan Pengembangan Sistem Tanya Jawab Al-Qur'an (RAG)

> **Judul Penelitian:** Implementasi Retrieval Augmented Generation untuk Sistem Tanya Jawab Al-Qur'an Berbasis Similarity Search
> **Peneliti:** Muhammad Rezka Al Maghribi — NIM. 2210511086
> **Institusi:** Fakultas Ilmu Komputer, Universitas Pembangunan Nasional "Veteran" Jakarta
> **Status Dokumen:** v1.20 — **DOKUMEN HIDUP** — landasan utama + sinkronisasi dokumen operasional terbaru
> **Terakhir Diperbarui:** April 2026
> **Folder Tercakup:** `apps/backend/` ✅ | `apps/frontend/` ✅ | `apps/data_pipeline/` ✅ | `apps/evaluation/` ✅ | `docs/` ✅ | `tools/` ✅ | `docker-compose.yml` ✅

---

## Daftar Isi

1. [BRD — Business Requirements Document](#brd)
2. [PRD — Product Requirements Document](#prd)
3. [TRD — Technical Requirements Document](#trd)
4. [Analisis, Evaluasi & Problem Solving Proyek](#analisis)
5. [Respons terhadap Catatan Sidang Proposal](#sidang)
6. [Lampiran & Referensi](#lampiran)
7. [Sinkronisasi Dokumen Terbaru & Rekomendasi](#sinkronisasi)

---

<a name="brd"></a>
# BAGIAN 1 — BRD (Business Requirements Document)
## Pustaka Digital Al-Qur'an — Dokumen Kebutuhan Bisnis

---

### 1.1 Ringkasan Eksekutif

Proyek ini mengembangkan sistem tanya jawab Al-Qur'an berbasis teknologi *Retrieval-Augmented Generation* (RAG) sebagai Tugas Akhir (Skripsi) program S1 Informatika. Sistem hadir dalam bentuk aplikasi mobile Android yang terhubung ke backend Python, dengan basis pengetahuan yang dibatasi secara ketat hanya pada dataset resmi Kementerian Agama RI (Kemenag RI) yang dikelola oleh Lajnah Pentashihan Mushaf Al-Qur'an (LPMQ).

Permasalahan inti yang diselesaikan: model LLM generatif rentan terhadap fenomena *hallucination* — menghasilkan informasi yang tampak meyakinkan secara linguistik namun faktanya tidak benar atau tidak memiliki dasar dalam teks otoritatif. Dalam domain keagamaan Islam, risiko ini sangat kritis karena model dapat "mengarang" ayat, tafsir, atau pendapat ulama yang tidak pernah ada. Arsitektur RAG dengan mekanisme *grounded generation* dan *score gate* menjadi solusi teknis atas permasalahan ini.

### 1.2 Latar Belakang & Justifikasi Bisnis

#### 1.2.1 Masalah Halusinasi LLM pada Domain Keagamaan

Model LLM adalah sistem prediksi probabilistik yang mengoptimalkan kelancaran bahasa (*fluency*) di atas kebenaran faktual (*faithfulness*). Terdapat dua jenis halusinasi yang relevan:

- **Intrinsic Hallucination:** Output model bertentangan dengan informasi dalam konteks input yang diberikan.
- **Extrinsic Hallucination:** Model memfabrikasi informasi yang tidak dapat diverifikasi dari sumber manapun, namun disajikan sebagai fakta.

Dalam konteks Al-Qur'an digital, *Extrinsic Hallucination* adalah ancaman terbesar karena model dapat mengarang nomor ayat, nama surah, atau isi tafsir yang tidak pernah ada — dan penyampaiannya terdengar sangat otentik bagi pengguna awam.

#### 1.2.2 Data & Riset Pendahuluan

Penelitian ini didukung oleh data empiris yang kuat:

| Sumber Data | Temuan | Relevansi |
|-------------|--------|-----------|
| Survei Literasi Digital Kominfo (2022) | Skor indeks 3,54 ("sedang"); aspek keamanan digital terendah: 3,12 | Pengguna rentan terhadap informasi AI yang tidak terverifikasi |
| Survei Literasi Al-Qur'an Kemenag (2023), N=10.347 | Indeks 66,038 — didominasi kemampuan baca (*recitation*), bukan pemahaman tafsir (*comprehension*) | Kebutuhan tinggi akan alat bantu pemahaman makna |
| Wawancara Semi-Terstruktur (N=10, mahasiswa Muslim Pulau Jawa) | 80% sering mencari tafsir online; 70% meragukan keakuratan sumber | Demand nyata untuk sistem Q&A yang dapat dipercaya |
| Survei Online Pendahuluan (N=25) | 56% menyatakan "sangat penting" jawaban bersumber dari Tafsir Kemenag RI; "keakuratan jawaban" menjadi prioritas fitur #1 | Pengguna mengutamakan reliabilitas di atas kecepatan |

#### 1.2.3 Gap Penelitian

Berdasarkan pemetaan 10 penelitian terdahulu, gap yang diidentifikasi:
- Mayoritas penelitian RAG Islam berfokus pada domain Fatwa/Fiqh, bukan Tafsir Al-Qur'an
- Penelitian berbahasa Indonesia menggunakan dataset tidak resmi (bukan Kemenag RI)
- Belum ada yang menggabungkan: (a) dataset resmi LPMQ, (b) platform mobile Android, dan (c) evaluasi otomatis berbasis LLM-as-a-Judge (DeepEval + BERTScore)

### 1.3 Tujuan Bisnis

| # | Tujuan | Indikator Keberhasilan | Prioritas |
|---|--------|------------------------|-----------|
| B-01 | Menyediakan tanya jawab Al-Qur'an akurat berbahasa Indonesia | 100% jawaban merujuk ke ayat Kemenag RI yang dapat diverifikasi | Kritis |
| B-02 | Mencegah halusinasi LLM pada domain keagamaan | Skor Faithfulness (DeepEval) terukur; tingkat halusinasi ditekan ≤ 15% | Kritis |
| B-03 | Menghasilkan jawaban yang relevan dengan pertanyaan | Answer Relevancy (DeepEval) terukur dan tinggi | Tinggi |
| B-04 | Validitas semantik jawaban | BERTScore F1 mendekati jawaban referensi pakar | Tinggi |
| B-05 | Keamanan & keandalan layanan | Autentikasi Firebase, rate limiting, fallback LLM tersedia | Tinggi |
| B-06 | Pengalaman percakapan kontekstual | Sistem mendukung multi-turn conversation dengan riwayat | Sedang |
| B-07 | Kontribusi ilmiah yang valid untuk Tugas Akhir | Dokumentasi teknis lengkap, evaluasi kuantitatif tersedia, lolos sidang | Kritis |

### 1.4 Pemangku Kepentingan (Stakeholders)

| Pemangku Kepentingan | Peran | Kepentingan Utama |
|----------------------|-------|--------------------|
| Muhammad Rezka Al Maghribi | Pengembang & Penulis TA | Kelulusan, validitas sistem, kontribusi ilmiah |
| Musthofa Galih Pradana, S.Kom., M.Kom. | Dosen Pembimbing I | Kualitas teknis implementasi |
| Radinal Setyadinsa, S.Pd., M.T.I. | Dosen Pembimbing II | Metodologi penelitian, arsitektur sistem |
| Pak Noor Falih | Dosen Penguji I | Validasi teologis, penerimaan tafsir lintas mazhab |
| Pak Panji Muslim | Dosen Penguji II | Arsitektur perangkat lunak, standar engineering |
| Mahasiswa Muslim Indonesia (target primer) | Pengguna Akhir | Kemudahan akses, akurasi, keandalan sumber |
| LPMQ / Kemenag RI | Penyedia Data | Integritas dataset Al-Qur'an resmi |
| Institusi Akademik (UPN Veteran Jakarta) | Pemilik HKI | Reputasi, standar akademik |

### 1.5 Ruang Lingkup Bisnis

**Yang termasuk dalam ruang lingkup:**
- Tanya jawab seputar isi Al-Qur'an berbahasa Indonesia
- Basis pengetahuan: Teks Ayat (Rasm Usmani), Terjemahan, Tafsir Wajiz, Tafsir Tahlili dari Kemenag RI
- Platform: Aplikasi mobile Android (melalui Flutter)
- Autentikasi pengguna via Firebase (Google OAuth & Email/Password)
- Penyimpanan riwayat percakapan per sesi via Firestore
- Evaluasi otomatis kualitas sistem (DeepEval & BERTScore)
- Pengujian Black-box & UAT dengan responden mahasiswa Muslim

**Yang tidak termasuk dalam ruang lingkup:**
- Hadits, Kitab Fikih, atau sumber hukum Islam di luar Al-Qur'an Kemenag RI
- Platform iOS (tidak dalam cakupan penelitian ini)
- Dukungan bahasa selain Bahasa Indonesia
- Fitur audio/pembacaan ayat

### 1.6 Asumsi Bisnis

- Dataset Al-Qur'an telah berhasil diakses dari API Kemenag (LPMQ) dan diproses ke dalam Qdrant vector database sebelum sistem berjalan
- Google Gemini API tersedia sebagai penyedia LLM
- Firebase tersedia untuk autentikasi dan Firestore untuk penyimpanan riwayat
- Pengguna memiliki perangkat Android minimal versi 8.0 (Oreo) dan akses internet

### 1.7 Risiko Bisnis & Mitigasi

| Risiko | Tingkat | Mitigasi yang Sudah Diimplementasikan |
|--------|---------|----------------------------------------|
| Halusinasi LLM pada teks keagamaan | Kritis | Score gate (threshold 0.80), grounded generation prompt, negative rejection |
| Konten tafsir tidak diterima lintas mazhab | Tinggi | Sumber tunggal resmi Kemenag RI (LPMQ); pengujian pakar dari berbagai latar belakang |
| Kegagalan Google Gemini API | Tinggi | Fallback otomatis ke model sekunder (Gemini 2.0 Flash) |
| Penyalahgunaan API (overload) | Sedang | Rate limiting 10 req/menit per IP via SlowAPI |
| Pertanyaan di luar domain Al-Qur'an | Sedang | LLM wajib menolak jika konteks tidak relevan (negative rejection prompt) |
| Keterbatasan spesifikasi hardware developer | Sedang | Model embedding dijalankan di CPU; LLM via cloud API (tidak lokal) |

---

<a name="prd"></a>
# BAGIAN 2 — PRD (Product Requirements Document)
## Pustaka Digital Al-Qur'an — Spesifikasi Produk

---

### 2.1 Visi Produk

Menjadi referensi digital terpercaya bagi masyarakat Muslim Indonesia untuk memahami Al-Qur'an melalui antarmuka percakapan yang natural di perangkat mobile, dengan jaminan setiap jawaban dapat dilacak ke sumber ayat resmi yang valid dan terverifikasi.

### 2.2 Target Pengguna

**Pengguna Primer:** Mahasiswa Muslim Indonesia yang berdomisili di Pulau Jawa, tergolong *digital natives*, aktif menggunakan internet namun memiliki kemampuan literasi kritis terhadap sumber keagamaan yang perlu ditingkatkan.

**Ukuran Populasi:** ~8,1 juta mahasiswa Muslim Indonesia. Minimum sampel UAT berdasarkan rumus Slovin (e=10%): **100 responden**.

**Profil Persona:**

| Persona | Deskripsi | Kebutuhan Utama |
|---------|-----------|-----------------|
| Mahasiswa Pencari Referensi | Mencari ayat untuk tugas/makalah | Akurasi sitasi, transparansi sumber |
| Pengguna Awam | Ingin memahami makna ayat topik tertentu | Kemudahan bahasa, jawaban naratif |
| Pendidik Muda | Mencari ayat untuk bahan ajar | Kelengkapan referensi (Arab + terjemahan + tafsir) |

### 2.3 Arsitektur Layar & Navigasi Aplikasi

Berdasarkan struktur `apps/frontend/lib/views/`, aplikasi memiliki empat layar utama:

```
Aplikasi Q&A Al-Qur'an
│
├── WelcomeView  (`/`)      ← Entry point; auto-redirect ke `/chat` jika sudah login
│   └── Komponen: LogoGlowWidget, TitleSection, GoogleSignInButton,
│                 EmailSignInButton, ImageGridDecoration, TermsText
│
├── LoginView    (`/login`) ← Form autentikasi email/password
│
├── ChatView     (`/chat`)  ← Layar utama tanya jawab (fitur inti)
│   ├── ChatAppBar
│   ├── Drawer (SidebarMenu)
│   │   ├── DrawerHeaderNewChat
│   │   ├── DrawerUserProfile
│   │   ├── ChatSessionGroupedList
│   │   ├── ChatSessionTile
│   │   └── DrawerFooterNavigation
│   ├── AiMessageBubble + AiReferenceCard
│   ├── UserMessageBubble (edit/delete hanya pesan terakhir)
│   ├── MessageActionChips (copy, share)
│   ├── TypingDots (indikator 3 titik animasi 1200ms)
│   └── ChatInputComposer (floating di bawah)
│
└── SettingsView (`/settings`) ← Pengaturan pengguna

ThemeMode: ThemeMode.dark (default dark, mendukung light)
Provider: ChangeNotifierProvider(create: (_) => ChatViewModel())
Firebase: inisialisasi di main() sebelum runApp
```

### 2.4 Fitur Produk

#### F-01: Autentikasi Pengguna

**Deskripsi:** Pengguna harus terautentikasi sebelum mengakses fitur tanya jawab.

**Kriteria Penerimaan:**
- Mendukung dua metode masuk: Google OAuth dan Email/Password
- Sesi pengguna dipertahankan; tidak perlu login ulang setiap buka aplikasi
- Logout tersedia dari `DrawerUserProfile` atau `SettingsView`
- Token Firebase dikirim otomatis di header setiap request ke backend

#### F-02: Tanya Jawab Al-Qur'an (Mode Langsung)

**Kriteria Penerimaan:**
- Pertanyaan dikirim melalui `ChatInputComposer` (3–500 karakter)
- Sistem menampilkan *loading indicator* selama proses berlangsung
- Jawaban ditampilkan di `AiMessageBubble` dalam format naratif bahasa Indonesia
- Referensi ayat ditampilkan di `AiReferenceCard`
- Jika tidak ada ayat relevan (skor < 0.80), pesan penolakan sopan ditampilkan
- Skor similarity tidak ditampilkan langsung ke pengguna di UI

#### F-03: Tanya Jawab Al-Qur'an (Mode Streaming / SSE)

**Kriteria Penerimaan:**
- Referensi ayat muncul terlebih dahulu sebelum teks jawaban mulai mengalir
- Token jawaban di-append secara real-time ke `AiMessageBubble`
- Indikator "mengetik..." tampil selama streaming berlangsung
- Jika streaming gagal di tengah, pesan error ditampilkan (tidak silent fail)

#### F-04: Memori Percakapan Multi-Turn

**Kriteria Penerimaan:**
- Riwayat dikirim ke backend sebagai `riwayat_percakapan` (maks. 10 pesan)
- Pengguna dapat mengajukan pertanyaan lanjutan tanpa mengulang konteks
- LLM menggunakan riwayat untuk memahami referensi implisit, namun jawaban tetap di-*ground* pada ayat yang ditemukan
- Tiap pesan riwayat dibatasi 2000 karakter

#### F-05: Manajemen Sesi Chat

**Kriteria Penerimaan:**
- Sesi percakapan disimpan di Firestore per pengguna
- Daftar sesi tampil di drawer dengan pengelompokan kronologis
- Tombol "New Chat" tersedia untuk memulai sesi baru
- Pengguna dapat beralih antar sesi tanpa kehilangan riwayat

#### F-06: Tampilan Referensi Ayat Lengkap (`AiReferenceCard`)

**Kriteria Penerimaan:**
- Nama surah dan nomor ayat ditampilkan dengan jelas
- Teks Arab (Rasm Usmani) ditampilkan dengan font yang benar (rata kanan, harakat lengkap)
- Terjemahan bahasa Indonesia ditampilkan di bawah teks Arab
- Transliterasi Latin tersedia
- Pengguna dapat menyalin atau membagikan teks via `MessageActionChips` (powered by `share_plus`)
- Jawaban LLM yang mengandung format Markdown (bold, heading, list) di-render dengan benar via `flutter_markdown`

#### F-07: Pengaturan Pengguna (`SettingsView`)

**Kriteria Penerimaan:**
- Informasi akun ditampilkan (nama, email, foto profil dari Firebase)
- Opsi logout tersedia
- Pengguna dapat mengatur jumlah ayat referensi (`top_k`: 1–5)

#### F-08: Penanganan Koneksi & Error

**Kriteria Penerimaan:**
- Koneksi gagal (`ClientException`) → `NlpCancelledException` → pesan "Response dihentikan." di bubble AI
- Token kedaluwarsa (401) → SnackBar merah dengan tombol "Login Ulang" yang redirect ke `WelcomeView`
- Server error (500) → pesan error di bubble AI, tidak crash
- Rate limit (429) → pesan error di bubble AI
- Timeout setelah retry → pesan "...terlalu lama..." di bubble AI

#### F-09: Stop Response (Fitur Tambahan)

**Deskripsi:** Pengguna dapat menghentikan generasi jawaban AI yang sedang berlangsung, mirip tombol Stop di ChatGPT.

**Kriteria Penerimaan:**
- Saat `isLoading = true`, tombol Send berubah menjadi **tombol Stop** berwarna merah dengan animasi pulse
- Menekan Stop memanggil `ChatViewModel.stopResponse()` yang menutup `http.Client` aktif
- Bubble AI menampilkan pesan "Response dihentikan." sebagai tanda bahwa stop berhasil
- Tombol Stop hilang segera setelah request dibatalkan

#### F-10: Manajemen Multi-Sesi

**Deskripsi:** Pengguna dapat mengelola beberapa sesi percakapan secara bersamaan.

**Kriteria Penerimaan:**
- Sesi baru dibuat dengan judul "Obrolan Baru", otomatis berganti ke 25 karakter pertama pertanyaan
- Sesi dikelompokkan: Hari Ini / 7 Hari Terakhir / 30 Hari Terakhir / Lebih Lama
- Setiap sesi memiliki menu konteks (via `PopupMenuButton`): "Ganti Nama" dan "Hapus"
- Hapus sesi memunculkan konfirmasi dialog (`requestDeleteSession` → `confirmDeleteSession`)
- Jika semua sesi dihapus, sesi baru dibuat otomatis
- Logout (`clearAllSessions()`) menghapus semua state lokal

### 2.5 Kebutuhan Fungsional Sistem (Sesuai Proposal Tabel 3.1)

| ID | Nama Kebutuhan | Deskripsi |
|----|----------------|-----------|
| KF-01 | Input Pertanyaan | Menerima pertanyaan teks bahasa Indonesia terkait Al-Qur'an |
| KF-02 | Semantic Retrieval | Pencarian berbasis vektor untuk menemukan ayat relevan secara makna |
| KF-03 | Grounded Generation | Jawaban hanya bersumber dari konteks dokumen yang ditemukan; menolak jika tidak tersedia |
| KF-04 | Sitasi Sumber | Setiap jawaban menyertakan rujukan eksplisit (nama surah, nomor ayat, tafsir) |
| KF-05 | Antarmuka Mobile | Menampilkan teks Arab dan metadata dengan format yang mudah dibaca di mobile |
| KF-06 | Riwayat Percakapan | Menyimpan dan menampilkan riwayat percakapan per sesi per pengguna |

### 2.6 Kebutuhan Non-Fungsional (Sesuai Proposal Tabel 3.2)

| Kategori | Deskripsi | Target |
|----------|-----------|--------|
| **Reliabilitas Tinggi** | Prioritas utama: Faithfulness & Answer Relevancy di atas kecepatan | Pengguna toleran 5–10 detik demi jawaban akurat secara teologis |
| Kompatibilitas | Aplikasi mobile berjalan lancar | Android minimal versi 8.0 (Oreo) |
| Integritas Data | Teks Al-Qur'an yang ditampilkan | Sesuai standar Rasm Usmani Kemenag RI |
| Keamanan | Semua endpoint sensitif | Wajib Firebase Bearer Token |
| Rate Limiting | Pembatasan request | 10 request/menit per IP |
| Dokumentasi API | Tersedia otomatis | Swagger UI di `/docs`, ReDoc di `/redoc` |

### 2.7 Strategi Pengujian Produk

#### 2.7.1 Black-Box Testing (Fungsional)

10 skenario utama (Lampiran 6 Proposal):

| # | Skenario | Ekspektasi |
|---|----------|------------|
| 1 | Validasi input & koneksi API | Tidak crash, loading indicator muncul, respons JSON diterima |
| 2 | Rendering teks Arab (Rasm Usmani) | Font benar, rata kanan, harakat lengkap |
| 3 | Negative Rejection (pertanyaan di luar konteks) | Pesan penolakan sopan, tidak mengarang dalil |
| 4 | Penanganan koneksi gagal | Pesan error informatif, tidak force close |
| 5 | Semantic search non-keyword | Berhasil retrieve ayat relevan tanpa keyword eksplisit |
| 6–10 | UAT (Faithfulness, Sitasi, Relevansi, Konsistensi, Tone) | Sesuai standar tafsir Kemenag, bebas halusinasi |

#### 2.7.2 Evaluasi Model Otomatis

| Framework | Metrik | Deskripsi | Target Minimum |
|-----------|--------|-----------|----------------|
| **DeepEval** | Faithfulness | Apakah semua klaim dalam jawaban dapat ditelusuri ke konteks ayat? | ≥ 0.70 |
| **DeepEval** | Answer Relevancy | Apakah jawaban langsung menjawab pertanyaan tanpa menyimpang? | ≥ 0.70 |
| **BERTScore** | F1 | Kesamaan semantik jawaban sistem vs. jawaban referensi | ≥ 0.50 |
| **Custom** | Negative Rejection Rate | % pertanyaan non-Qur'an yang berhasil ditolak sistem | **100%** |

#### 2.7.3 User Acceptance Testing (UAT)

Dua lapisan penguji:
- **Ahli Teologi (Pakar Al-Qur'an/Ustadz):** Validasi kebenaran konten dan keamanan teologis — minimal 2–3 pakar dari latar belakang berbeda (sesuai masukan Penguji I)
- **Pengguna Target (Mahasiswa Muslim):** Validasi usability dan kepuasan — minimal 100 responden (Slovin)

---

<a name="trd"></a>
# BAGIAN 3 — TRD (Technical Requirements Document)
## Pustaka Digital Al-Qur'an — Spesifikasi Teknis

---

### 3.1 Arsitektur Sistem Keseluruhan

Sistem terdiri dari 4 komponen utama yang saling terintegrasi:

```
╔══════════════════════════════════════════════════════════╗
║         ARSITEKTUR SISTEM TANYA JAWAB AL-QUR'AN          ║
╚══════════════════════════════════════════════════════════╝

[A] DATA PIPELINE (Python — offline, pra-proses)
──────────────────────────────────────────────────
  API Kemenag (LPMQ)
       │ ingestion.py
       ▼
  document_builder.py → chunking.py → Hybrid Embedding
       │
       ▼
  Qdrant Vector Database (quran_hybrid_collection)
       │
       │ Vector Store (saat runtime)
       ▼

[B] BACKEND (Python / FastAPI — online, runtime)
──────────────────────────────────────────────────
  Middleware: firebase_auth | CORS | Rate Limiter
       │
  Routers: GET / | GET /health | POST /api/ask | POST /api/ask/stream
       │
  RAGService: retrieve → deduplicate → sort → score_gate → generate
       ├── EmbeddingService (multilingual-e5-base + AsyncQdrantClient)
       └── LLMService (Gemini 2.5 Flash → Fallback: Gemini 2.0 Flash)
       │
       │ REST API (JSON) / SSE
       ▼

[C] FRONTEND (Flutter / Dart / MVVM — Android)
──────────────────────────────────────────────────
  View Layer       ←→  ViewModel Layer  ←→  Service Layer
  WelcomeView           ChatViewModel        NlpService
  LoginView             (State Mgmt)         AuthService
  ChatView                                   FirestoreService
  SettingsView
  Widgets (Chat, Drawer, Welcome)
       │
  Firebase Auth (Token) → NlpService → Backend API
  Firestore ← Riwayat Sesi Percakapan

[D] EVALUATION (Python — offline, pasca-development)
──────────────────────────────────────────────────
  eval_dataset.json → run_evaluation.py
                           ├── DeepEval  → Faithfulness, Answer Relevancy
                           └── BERTScore → Precision / Recall / F1
```

### 3.2 Struktur Folder Proyek Lengkap

```
TA/
├── apps/backend/
│   ├── .env.example
│   ├── Dockerfile
│   ├── requirements.txt
│   └── app/
│       ├── config.py                ← Settings terpusat (Pydantic Settings, lru_cache)
│       ├── dependencies.py          ← DI container & service singleton
│       ├── main.py                  ← FastAPI instance, middleware, router
│       ├── test_main.py             ← Legacy test entry point
│       ├── middleware/
│       │   └── firebase_auth.py     ← Verifikasi Firebase ID Token (lazy init)
│       ├── models/
│       │   └── schemas.py           ← Pydantic request/response schema
│       ├── routers/
│       │   ├── ask.py               ← POST /api/ask & /api/ask/stream
│       │   └── health.py            ← GET / & /health
│       ├── services/
│       │   ├── embedding_service.py ← HuggingFace embedding + Qdrant async retrieval
│       │   ├── llm_service.py       ← Gemini wrapper + fallback + streaming
│       │   └── rag_service.py       ← Pipeline RAG orkestrator
│       └── tests/
│           ├── conftest.py
│           ├── test_ask.py
│           ├── test_ask_riwayat.py
│           ├── test_auth.py
│           ├── test_conversation_edge_cases.py
│           ├── test_conversation_integration.py
│           ├── test_health.py
│           ├── test_llm_service.py
│           ├── test_memory_buffer.py
│           ├── test_rag_service.py
│           └── test_schemas.py
│
├── apps/frontend/
│   ├── android/ | ios/ | linux/ | macos/ | web/ | windows/
│   ├── test/
│   │   ├── models/message_model_test.dart
│   │   ├── services/nlp_service_test.dart
│   │   └── viewmodels/chat_viewmodel_test.dart
│   └── lib/
│       ├── config/
│       │   ├── api_config.dart      ← Base URL, endpoint, timeout
│       │   └── app_theme.dart       ← Theme, warna, tipografi
│       ├── models/
│       │   └── message_model.dart   ← Data class pesan chat
│       ├── services/
│       │   ├── auth_service.dart    ← Firebase Auth wrapper
│       │   ├── firestore_service.dart ← CRUD sesi ke Firestore
│       │   └── nlp_service.dart     ← HTTP client ke backend RAG
│       ├── viewmodels/
│       │   └── chat_viewmodel.dart  ← State management (ChangeNotifier)
│       ├── views/
│       │   ├── widgets/
│       │   │   ├── chat/
│       │   │   │   ├── ai_message_bubble.dart
│       │   │   │   ├── ai_reference_card.dart
│       │   │   │   ├── chat_app_bar.dart
│       │   │   │   ├── chat_input_composer.dart
│       │   │   │   ├── message_action_chips.dart
│       │   │   │   └── user_message_bubble.dart
│       │   │   ├── drawer/
│       │   │   │   ├── chat_session_grouped_list.dart
│       │   │   │   ├── chat_session_tile.dart
│       │   │   │   ├── drawer_footer_navigation.dart
│       │   │   │   ├── drawer_header_new_chat.dart
│       │   │   │   └── drawer_user_profile.dart
│       │   │   ├── welcome/
│       │   │   │   ├── email_sign_in_button.dart
│       │   │   │   ├── google_sign_in_button.dart
│       │   │   │   ├── image_grid_decoration.dart
│       │   │   │   ├── logo_glow_widget.dart
│       │   │   │   ├── terms_text.dart
│       │   │   │   └── title_section.dart
│       │   │   └── sidebar_menu.dart
│       │   ├── chat_view.dart
│       │   ├── login_view.dart
│       │   ├── settings_view.dart
│       │   └── welcome_view.dart
│       ├── firebase_options.dart
│       └── main.dart
│
├── apps/data_pipeline/
│   ├── chunking.py                  ← Structural chunking per ayat
│   ├── document_builder.py          ← Builder dokumen + metadata per ayat
│   ├── ingestion.py                 ← Ingestion end-to-end ke Qdrant
│   └── requirements.txt
│
├── apps/evaluation/
│   ├── eval_dataset.json            ← Dataset Q&A ground truth
│   ├── README.md                    ← Panduan evaluasi
│   ├── requirements.txt
│   └── run_evaluation.py            ← Script DeepEval + BERTScore
│
└── docker-compose.yml               ← ⏳ Belum diterima
```

### 3.3 Pola Arsitektur Perangkat Lunak

#### 3.3.1 Backend — Layered Architecture

| Lapisan | File | Tanggung Jawab |
|---------|------|----------------|
| Transport | `main.py` | FastAPI instance, middleware, router registration, lifespan |
| Routing | `routers/ask.py`, `routers/health.py` | HTTP endpoint, rate limiting, auth dependency |
| Schema | `models/schemas.py` | Validasi request/response (Pydantic v2) |
| Middleware | `middleware/firebase_auth.py` | Cross-cutting concern: autentikasi token |
| Orchestration | `services/rag_service.py` | Pipeline RAG end-to-end |
| Service | `services/embedding_service.py`, `services/llm_service.py` | Akses ke model AI dan vector DB |
| Config | `config.py`, `dependencies.py` | Settings terpusat & DI container |

#### 3.3.2 Frontend — MVVM (Model-View-ViewModel)

```
Model                      ViewModel                   View
───────────────────────    ──────────────────────────  ──────────────────
message_model.dart     ←→  chat_viewmodel.dart      →  chat_view.dart
(Struktur data pesan)       (Business logic,            (UI rendering,
                             state management,           widget tree,
                             orkestrasi services)        user interaction)
                                   │
                          ┌────────┴────────┐
                          ▼                 ▼
                    NlpService       FirestoreService
                    AuthService
                    (External I/O)
```

**Keunggulan pola MVVM:** View tidak mengandung logic — hanya merespons perubahan state dari ViewModel. ViewModel dapat di-test secara unit tanpa UI (`chat_viewmodel_test.dart`). Service layer dapat di-mock untuk testing terisolasi (`nlp_service_test.dart`).

#### 3.3.3 Prinsip Software Engineering yang Diterapkan

Sesuai masukan Penguji II (Pak Panji Muslim):

| Prinsip | Implementasi dalam Proyek |
|---------|---------------------------|
| **Single Responsibility** | Setiap file memiliki satu tanggung jawab — `config.py` hanya setting, `schemas.py` hanya schema, `rag_service.py` hanya orkestrator |
| **Dependency Injection** | Service diinisialisasi sekali di startup, di-inject via `FastAPI Depends()` |
| **Separation of Concerns** | Backend: Routing ≠ Service ≠ Schema; Frontend: View ≠ ViewModel ≠ Service |
| **Interface Segregation** | Health endpoint tidak memerlukan autentikasi; tanya jawab endpoint wajib |
| **Fail-Fast** | Pydantic validasi request di boundary masuk; error langsung dikembalikan |
| **DRY** | Template prompt terpusat di `llm_service.py`; threshold terpusat di `config.py` |
| **Observability** | Logging terstruktur di setiap layer dengan format konsisten |
| **Stateless Backend** | Backend tidak menyimpan state session; semua state dikelola klien + Firestore |

### 3.4 Spesifikasi Teknis — Backend

#### 3.4.1 Stack Teknologi Backend

| Komponen | Teknologi | Versi | Justifikasi |
|----------|-----------|-------|-------------|
| Framework Web | FastAPI | ≥ 0.115.0 | Async-native, auto OpenAPI docs, type-safe |
| ASGI Server | Uvicorn | ≥ 0.34.0 | High-performance ASGI |
| Validasi | Pydantic v2 | ≥ 2.10.0 | Type-safe request/response |
| Embedding Model | `intfloat/multilingual-e5-base` | ≥ 3.0.0 | Multilingal (ID+AR+EN), lokal di CPU, gratis |
| LLM Primary | Google Gemini 2.5 Flash | API | Dukungan Bahasa Indonesia kuat, biaya efisien |
| LLM Fallback | Google Gemini 2.0 Flash | API | Cadangan otomatis dalam ekosistem yang sama |
| Vector DB | Qdrant | ≥ 1.12.0 | Self-hosted, HNSW, cosine similarity |
| Auth | Firebase Admin SDK | ≥ 6.6.0 | Integrasi native dengan Flutter |
| Rate Limiting | SlowAPI | ≥ 0.1.9 | In-memory, konfigurabel |
| Testing | pytest + pytest-asyncio + httpx | ≥ 8.3.0 | Async test support penuh |

#### 3.4.2 Justifikasi Cosine Similarity

Sesuai masukan Penguji II (meminta referensi Yahadi et al. dan justifikasi akademis):

Cosine similarity dipilih sebagai metrik jarak karena empat alasan teknis:

1. **Independen terhadap panjang teks:** Mengukur sudut antar vektor, bukan magnitude — sehingga ayat pendek dan panjang dapat dibandingkan secara adil tanpa bias panjang dokumen.
2. **Optimal untuk embedding ternormalisasi:** Model `intfloat/multilingual-e5-base` menghasilkan vektor yang dinormalisasi (`normalize_embeddings=True`), sehingga cosine similarity setara dengan dot product — secara komputasional paling efisien.
3. **Standar industri untuk semantic search:** Digunakan secara konsisten dalam literatur terkait (Azarmi & Vestal, 2023; Mohammed et al., 2025; Yahadi et al.).
4. **Interpretabilitas:** Nilai 0–1 mudah diinterpretasikan sebagai "tingkat kemiripan semantik" dengan threshold yang dapat dikonfigurasi.

Formula: `cos(θ) = (A · B) / (||A|| × ||B||)`. Nilai mendekati 1 = sangat mirip secara semantik; mendekati 0 = tidak mirip.

#### 3.4.3 Alur Pipeline RAG (Detail)

```
Pertanyaan Pengguna (Bahasa Indonesia)
          │
[1] PREFIX QUERY
    "query: {pertanyaan}"
    Wajib untuk model E5 agar similarity optimal
          │
[2] VEKTORISASI
    multilingual-e5-base → vektor 768 dimensi
          │
[3] SIMILARITY SEARCH (Qdrant)
    HNSW ef=128, cosine similarity
    K = min(top_k + 2, 10)  ← over-fetch untuk margin deduplikasi
          │
[4] DEDUPLIKASI CHUNK
    Key: "{surah}-{ayat}" → pertahankan skor tertinggi per ayat
          │
[5] SORT & TRIM
    Descending by score → ambil top_k hasil saja
          │
[6] SCORE GATE
    Skor tertinggi < 0.80?
    ├── YA  → kembalikan LOW_RELEVANCE_MESSAGE (TANPA panggil LLM)
    └── TIDAK → lanjut
          │
[7] BUILD CONTEXT
    Per chunk: Surah + Ayat + Arab + Transliterasi + Terjemahan +
               Tafsir Wajiz + Tafsir Tahlili
          │
[8] PILIH PROMPT TEMPLATE
    Riwayat kosong? → QURAN_QA_PROMPT (single-turn)
    Riwayat ada?    → QURAN_QA_PROMPT_WITH_HISTORY (multi-turn)
          │
[9] LLM GENERATION (dengan fallback)
    Gemini 2.5 Flash → ainvoke/astream
    Gagal? → Gemini 2.0 Flash
    Gagal? → FALLBACK_MESSAGE (statis, tetap sertakan referensi)
          │
[10] RESPONSE
     Langsung:  QueryResponse (JSON)
     Streaming: SSE events — referensi → token... → done
```

#### 3.4.4 Mekanisme Fallback LLM

Sesuai masukan kedua penguji (Pak Noor Falih & Pak Panji Muslim):

```
LLM Primary (Gemini 2.5 Flash)
      │
      ├── SUKSES ────────────────────────────────→ Response ke User
      │
      └── GAGAL (quota/timeout/network)
                │
                ▼
          LLM Fallback (Gemini 2.0 Flash)
                │
                ├── SUKSES ────────────────────→ Response ke User
                └── GAGAL
                          │
                          ▼
                    FALLBACK_MESSAGE (Statis)
                    + Referensi Ayat (dari retrieval)
                          └─────────────────────→ Response ke User
                                                  (degraded gracefully)

Catatan streaming:
- Primary gagal SEBELUM token pertama → coba fallback
- Primary gagal DI TENGAH streaming   → berhenti, tidak fallback
  (untuk menghindari jawaban tidak koheren/terpotong)
```

#### 3.4.5 Spesifikasi Environment Variables Backend

| Variable | Default | Keterangan |
|----------|---------|------------|
| `QDRANT_URL` | `http://localhost:6333` | URL Qdrant vector database |
| `QDRANT_COLLECTION` | `quran_hybrid_collection` | Nama collection |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-base` | Model HuggingFace |
| `EMBEDDING_DEVICE` | `cpu` | Device inference (`cpu`/`cuda`) |
| `GEMINI_API_KEY` | `""` | **Wajib diisi** |
| `LLM_PRIMARY_MODEL` | `gemini-2.5-flash` | Model LLM utama |
| `LLM_FALLBACK_MODEL` | `gemini-2.0-flash` | Model cadangan |
| `LLM_TEMPERATURE` | `0.3` | Suhu generasi (rendah = konsisten) |
| `SIMILARITY_THRESHOLD` | `0.80` | Skor minimum cosine similarity |
| `RATE_LIMIT` | `10/minute` | Format SlowAPI |
| `FIREBASE_CREDENTIALS_PATH` | `""` | Path JSON credential Firebase |
| `AUTH_ENABLED` | `true` | Toggle autentikasi (false untuk dev) |
| `CORS_ORIGINS` | `["*"]` | Daftar origin CORS |

#### 3.4.6 Spesifikasi Endpoint API

| Endpoint | Method | Auth | Rate Limit | Deskripsi |
|----------|--------|------|------------|-----------|
| `/` | GET | ✗ | ✗ | Status dasar aplikasi |
| `/health` | GET | ✗ | ✗ | Health check + cek koneksi Qdrant |
| `/api/ask` | POST | ✅ Firebase | 10/menit | Tanya jawab langsung (JSON) |
| `/api/ask/stream` | POST | ✅ Firebase | 10/menit | Tanya jawab streaming (SSE) |
| `/docs` | GET | ✗ | ✗ | Swagger UI (auto-generated) |
| `/redoc` | GET | ✗ | ✗ | ReDoc documentation |

**Request Schema `/api/ask`:**
```json
{
  "pertanyaan": "string (3–500 chars, required)",
  "top_k": "integer (1–5, default: 3)",
  "riwayat_percakapan": [
    { "peran": "user | ai", "konten": "string (max 2000 chars)" }
  ]
}
```

**Response Schema (Sukses):**
```json
{
  "status": "success",
  "pertanyaan": "...",
  "jawaban_llm": "...",
  "referensi": [
    {
      "skor_kemiripan": 0.9231,
      "surah": "Al-Fatihah",
      "ayat": 4,
      "teks_arab": "مَالِكِ يَوْمِ الدِّينِ",
      "terjemahan": "Pemilik hari pembalasan.",
      "transliterasi": "maaliki yawmid-diin"
    }
  ],
  "skor_tertinggi": 0.9231
}
```

**HTTP Status Codes:**

| Code | Kondisi |
|------|---------|
| 200 | Sukses (termasuk kasus threshold tidak terpenuhi) |
| 401 | Token tidak ada / tidak valid / kedaluwarsa |
| 422 | Validasi request gagal (Pydantic) |
| 429 | Rate limit exceeded |
| 500 | Internal server error (ditangkap global exception handler) |

#### 3.4.7 Metadata Schema di Qdrant

| Field | Tipe | Sumber | Digunakan Oleh |
|-------|------|--------|----------------|
| `surah` | int | API Kemenag | RAGService, response |
| `nama_surah` | str | API Kemenag | RAGService, response, UI |
| `ayat` | int | API Kemenag | RAGService, response, UI |
| `teks_arab` | str | API Kemenag | LLM context, UI |
| `transliterasi` | str | API Kemenag | UI |
| `terjemahan` | str | API Kemenag | LLM context, UI |
| `tafsir_wajiz` | str | API Kemenag | LLM context (ringkas) |
| `tafsir_tahlili` | str | API Kemenag | LLM context (detail) |
| `kategori_surah` | str | API Kemenag | Metadata |
| `chunk_index` | int | chunking.py | Deduplikasi |
| `total_chunks` | int | chunking.py | Completeness check |

#### 3.4.8 Strategi Pengujian Backend (Dua Tier)

**Tier 1 — Unit & Integration Tests (Mock, tanpa infrastruktur aktif)**

Semua test ini berjalan tanpa Qdrant, LLM, atau Firebase aktif. Dependencies di-mock via `unittest.mock`. `conftest.py` menyediakan fixtures bersama: `test_client`, `mock_rag_service`, dan `_reset_rate_limiter` (autouse — reset SlowAPI state antar test untuk menghindari test pollution).

| File Test | Jenis | Cakupan Kunci |
|-----------|-------|---------------|
| `test_health.py` | Unit | `GET /` → status ok + versi; message mengandung "running" |
| `test_schemas.py` | Unit | QueryRequest (min/max length, top_k range 1–5, riwayat max 10 item, konten max 2000 char); QueryResponse, ErrorResponse, HealthResponse |
| `test_rag_service.py` | Unit | 0 chunk → NO_DATA_MESSAGE; skor < threshold → LOW_RELEVANCE_MESSAGE; skor ≥ threshold → panggil LLM; deduplikasi; sort descending; response schema lengkap |
| `test_memory_buffer.py` | Unit | Riwayat dikirim ke LLM sebagai teks; tanpa riwayat → string kosong; truncate 500 char; riwayat kosong = None; urutan multi-turn benar |
| `test_llm_service.py` | Unit | Primary sukses; primary gagal → fallback; keduanya gagal → FALLBACK_MESSAGE statis; prompt multi-turn vs single-turn dipilih benar |
| `test_ask.py` | Integration | 200 valid; 422 tanpa pertanyaan, pertanyaan pendek, top_k invalid; default top_k=3; referensi lengkap di response; rate limiter → 429 dalam 15 request |
| `test_ask_riwayat.py` | Integration | Riwayat diteruskan ke RAGService; tanpa riwayat → None; riwayat kosong → None; schema salah → 422; riwayat >10 → 422; konten >2000 → 422 |
| `test_auth.py` | Integration | AUTH_ENABLED=false → akses bebas; AUTH_ENABLED=true + no token → 401; token invalid → 401 |
| `test_conversation_edge_cases.py` | Edge | Referensi memiliki teks Arab + terjemahan; top_k mempengaruhi jumlah referensi; pertanyaan 3 char; pertanyaan 200 char; pertanyaan campur Arab |
| `test_conversation_integration.py` | Edge | Percakapan single-turn; multi-turn 2 giliran; multi-turn 3 giliran |

**Tier 2 — Integration Tests Real (Memerlukan backend Docker running)**

`test_conversation_integration.py` dan `test_conversation_edge_cases.py` mengirim HTTP request nyata ke `http://localhost:8000` dan memerlukan:
- `docker compose up --build -d` (backend + Qdrant)
- Qdrant terisi data 6.236 ayat
- `GEMINI_API_KEY` valid di `.env`
- Koneksi internet aktif
- Timeout 60 detik per request (Gemini bisa lambat)

Cara jalankan:
```bash
# Tier 1 (mock, cepat, tanpa infrastruktur)
pytest apps/backend/app/tests/ -v --ignore=apps/backend/app/tests/test_conversation_integration.py --ignore=apps/backend/app/tests/test_conversation_edge_cases.py

# Tier 2 (real backend, setelah docker compose up)
pytest apps/backend/app/tests/test_conversation_integration.py -v -s
pytest apps/backend/app/tests/test_conversation_edge_cases.py -v -s
```

### 3.5 Spesifikasi Teknis — Frontend

#### 3.5.1 Stack Teknologi Frontend

| Komponen | Teknologi | Versi | Deskripsi |
|----------|-----------|-------|-----------|
| Framework | Flutter | SDK `^3.11.0` | Cross-platform UI (Dart) |
| Arsitektur | MVVM | — | Model-View-ViewModel |
| State Management | **Provider** | `^6.1.2` | `ChatViewModel` sebagai `ChangeNotifier`, dikonsumsi View via `Consumer`/`context.watch` |
| Autentikasi | Firebase Auth | `^4.15.3` | Google OAuth (`google_sign_in ^6.2.1`) + Email/Password |
| Database Sesi | Cloud Firestore | `^4.14.0` | Riwayat percakapan per pengguna |
| HTTP Client | `http` | `^1.2.0` | Komunikasi ke backend REST API + SSE |
| Markdown Render | `flutter_markdown` | `^0.7.6` | Render jawaban LLM yang mengandung format Markdown |
| Berbagi Jawaban | `share_plus` | `^10.1.4` | Share jawaban ke aplikasi lain |
| Font | `google_fonts` | `^6.2.1` | Tipografi konsisten (termasuk font Arab-Latin) |
| Image Cache | `cached_network_image` | `^3.3.1` | Cache foto profil pengguna dari Firebase |
| URL Launcher | `url_launcher` | `^6.3.1` | Buka tautan dari dalam aplikasi |
| Test Mock | `mocktail` | `^1.0.4` | Mock dependencies di unit test Dart |
| Linting | `flutter_lints` | `^5.0.0` | Aturan kode Dart yang konsisten |

#### 3.5.2 Deskripsi Layer Frontend

**Model — `lib/models/message_model.dart`**

Tiga data class utama yang dikonfirmasi dari `message_model_test.dart`:

| Class | Field Utama | Keterangan |
|-------|-------------|------------|
| `VerseReference` | `surahName`, `ayatNumber`, `arabicText`, `translation`, **`transliteration`** (default `''`) | Data referensi ayat; `ayat` dari backend (int) dikonversi ke String; `fromJson` key: `surah`, `ayat`, `teks_arab`, `terjemahan`, `transliterasi`; field tidak ada → `''` |
| `MessageModel` | `id`, `text`, `sender` (enum), `timestamp`, `verseReferences?` | Satu pesan chat; `sender` menggunakan enum `MessageSender.user`/`MessageSender.ai` (bukan string); `verseReferences` null untuk pesan user |
| `ChatSession` | `id`, `title` (mutable), `createdAt`, `messages` (mutable list) | Satu sesi percakapan; default `title = "Obrolan Baru"`; `messages` dapat ditambah langsung (`session.messages.add(...)`) |

```dart
enum MessageSender { user, ai }

// serialisasi: MessageSender.user → "user", MessageSender.ai → "ai"
// fromJson default sender: MessageSender.user (bukan ai)
```

**Service — `lib/services/`**

| File | Interface & Tanggung Jawab |
|------|---------------------------|
| `auth_service.dart` | `signUpWithEmail(email, password)` — registrasi baru; `signInWithEmail(email, password)` — login email; `signInWithGoogle()` → `UserCredential?` (null jika dibatalkan) menggunakan `serverClientId` Google; `signOut()` — logout dari Firebase + Google Sign-In |
| `firestore_service.dart` | `saveUserProfile(User)` — upsert profil (set baru / update lastLogin); `getUserProfile(uid)` → `Map?`; `saveChatSession(uid, session)` — simpan/update sesi; `loadChatSessions(uid)` → List urut terbaru; `deleteChatSession(uid, sessionId)` |
| `nlp_service.dart` | `getAnswerFromVectorDB(query, {topK=3, client?, chatHistory?})` → `{answer, references, skor_tertinggi}`; retry `maxRetries=2` dengan delay `retryDelayMs`; timeout `timeoutSeconds=60`; token Firebase diambil via `FirebaseAuth.instance.currentUser.getIdToken()`; melempar `NlpException` atau `NlpCancelledException` |

**Error mapping di `NlpService` (aktual dari source code):**

| Exception | Kondisi | Pesan Aktual |
|-----------|---------|--------------|
| `NlpCancelledException` | `http.ClientException` (client ditutup) | — |
| `NlpException(statusCode: 401)` | HTTP 401 | "Sesi login telah berakhir. Silakan login ulang." |
| `NlpException(statusCode: 422)` | HTTP 422 | "Pertanyaan tidak valid. Pastikan pertanyaan minimal 3 karakter." |
| `NlpException(statusCode: 429)` | HTTP 429 | "Terlalu banyak pertanyaan. Tunggu sebentar lalu coba lagi." |
| `NlpException(statusCode: N)` | HTTP lainnya | "Server mengalami gangguan ({N}). Silakan coba lagi nanti." |
| `NlpException` (timeout) | `TimeoutException` setelah semua retry | "Server membutuhkan waktu terlalu lama untuk merespons." |
| `NlpException` (network) | `SocketException` | "Tidak dapat terhubung ke server. Periksa koneksi internet Anda." |

**Firebase Project:** `qur-an-rag` (Project Number: `890020745806`)
- **Android package:** `com.example.frontend`
- **Platforms dikonfigurasi:** Android, iOS, macOS, Web, Windows (Linux: `UnsupportedError`)
- **File konfigurasi:** `firebase_options.dart` (generated by FlutterFire CLI), `android/app/google-services.json`
- **Storage bucket:** `qur-an-rag.firebasestorage.app`

**`ApiConfig` — `lib/config/api_config.dart`:**

| Konstanta | Nilai | Keterangan |
|-----------|-------|------------|
| `isProduction` | `false` | Ubah ke `true` saat deployment |
| `timeoutSeconds` | `60` | Sesuai dengan timeout Gemini yang lambat |
| `maxRetries` | `2` | Retry otomatis saat network error |
| `retryDelayMs` | `1500` | Jeda antar retry |
| `_webDevUrl` | `http://localhost:8000` | Development via web/emulator |
| `_mobileDevUrl` | `http://192.168.0.101:8000` | Development via device fisik (IP lokal) |
| `_productionUrl` | `https://api.example.com` | **TODO: ganti saat deployment** |

`baseUrl` dipilih otomatis: production → `_productionUrl`; web → `_webDevUrl`; mobile → `_mobileDevUrl`.

**ViewModel — `lib/viewmodels/chat_viewmodel.dart`**

`ChatViewModel extends ChangeNotifier` — state holder tunggal untuk seluruh fitur chat:

| Property/Method | Deskripsi |
|-----------------|-----------|
| `sessions` | `List<ChatSession>` — semua sesi, sesi aktif pertama |
| `activeSessionId` | String? — ID sesi yang sedang dibuka |
| `currentChat` | Getter → `List<MessageModel>` percakapan aktif |
| `isLoading` | Boolean — digunakan untuk typing indicator |
| `lastError` | String? — error terakhir → SnackBar di View |
| `requiresReLogin` | Boolean — true jika error 401 → SnackBar dengan tombol "Login Ulang" |
| `isEditingMessage` | Boolean — true saat mode edit aktif → banner di `ChatInputComposer` |
| `textController` | `TextEditingController` — dikelola ViewModel, tidak di View |
| `scrollController` | `ScrollController` — auto-scroll setelah setiap pesan |
| `createNewSession()` | Buat sesi baru, insert di posisi 0, simpan ke Firestore |
| `switchSession(id)` | Pindah sesi aktif, batalkan edit mode jika aktif |
| `renameSession(id, title)` | Rename sesi + simpan ke Firestore |
| `deleteSession(id)` | Hapus sesi, jika kosong buat sesi baru otomatis |
| `clearAllSessions()` | Logout cleanup — reset semua state + buat sesi baru |
| `sendMessage({isRegenerate})` | Kirim pertanyaan ke backend via NlpService; tangani NlpCancelledException, NlpException (401), dan Exception umum |
| `editUserMessage(index)` | Mode edit: simpan index, isi textController — **pesan BELUM dihapus** sampai user tekan kirim (lazy delete, seperti ChatGPT) |
| `regenerateLastResponse()` | Hapus jawaban AI terakhir → kirim ulang pertanyaan user sebelumnya |
| `deleteMessage(index)` | Hapus pesan user + AI response setelahnya; atau hapus pesan AI saja |
| `stopResponse()` | Tutup `http.Client` aktif → request dibatalkan → `NlpCancelledException` dilempar |
| `loadUserSessions(uid)` | Load dari Firestore; jika kosong → simpan sesi current ke Firestore |
| `requestDeleteSession(id)` | Set `pendingDeleteSessionId` → UI tampilkan dialog konfirmasi |
| `confirmDeleteSession()` | Eksekusi hapus setelah konfirmasi dialog |
| `cancelDeleteSession()` | Batal hapus, clear pending ID |
| `cancelEditMode()` | Reset edit state + clear textController |

**Konstanta penting:**
- `_maxHistoryMessages = 10` — maks 10 pesan riwayat dikirim ke backend (5 giliran)
- Auto-title: 25 karakter pertama pertanyaan pertama + "..." jika lebih
- Memory buffer: ambil pesan SEBELUM pesan baru (bukan termasuk pesan yang baru dikirim)

**View — `lib/views/`**

| File/Folder | Detail Implementasi Aktual |
|-------------|---------------------------|
| `welcome_view.dart` | Auto-redirect ke `/chat` jika sudah login; animasi fade-in 800ms; loading overlay; background glow circle |
| `login_view.dart` | **Alur 2-step:** Step 1 = email (validasi regex), Step 2 = password (obscure toggle); **auto-register:** coba `signInWithEmail` → jika `user-not-found`/`invalid-credential` → coba `signUpWithEmail` otomatis; pesan error ramah pengguna via `_friendlyAuthError()`; juga mendukung Google Sign-In langsung dari layar ini |
| `chat_view.dart` | `Consumer<ChatViewModel>`; SnackBar error + tombol "Login Ulang" (401); typing indicator `_TypingDots` 1200ms; edit/delete/regenerate hanya pesan terakhir |
| `settings_view.dart` | Header dengan tombol ✕; **profil section:** avatar + nama + email, fallback avatar = inisial 2 huruf berwarna primary; **Tema Aplikasi** (bottom sheet, belum fungsional — placeholder); label versi "Qur'an RAG v1.0.0"; **logout:** `clearAllSessions()` + `signOut()` + `pushNamedAndRemoveUntil('/')` |
| `sidebar_menu.dart` | **Search bar** filter sesi by judul atau isi pesan; `DrawerHeaderNewChat` → `ChatSessionGroupedList` → drawer footer; **About dialog** menampilkan sumber dataset LPMQ, 7 metadata chip (Arab, Terjemahan, Transliterasi, Tafsir Wajiz & Tahlili, Catatan Kaki, Info Surah, Kategori), badge "6.236 ayat"; **Rename dialog** inline `AlertDialog`; **Delete dialog** dengan peringatan merah `Icons.warning_amber_rounded` |

**Widget Komponen Chat (`widgets/chat/`):**

| Widget | Detail |
|--------|--------|
| `AiMessageBubble` | Header "Qur'an RAG" + timestamp; `MarkdownBody` dengan style Inter (p, strong, em, h1-h3, listBullet, code, codeblock, blockquote); `GoogleFonts.sourceCodePro` untuk inline code; `url_launcher` untuk link dalam Markdown; kartu referensi di bawah bubble |
| `AiReferenceCard` | Expandable card dengan animasi `SizeTransition` 250ms; teks Arab dengan **`GoogleFonts.amiri`** font, `Directionality.rtl`, `textAlign: right`, `fontSize: 24`, **`height: 2.2`** (mencegah harakat terpotong); transliterasi italic; terjemahan dalam tanda kutip |
| `ChatInputComposer` | `BackdropFilter` blur 8px; banner mode edit dengan tombol ✕ (cancel); auto-resize max 128px; tombol Send dengan press animation; **tombol Stop** (pulse animation merah) saat `isLoading`; disclaimer "Jawaban dihasilkan dari dataset Al-Qur'an LPMQ Kemenag." |
| `MessageActionChips` | Wrap chips: Salin, Bagikan (`share_plus` dengan prefix "[Qur'an RAG]\n\n"), Regenerate (opsional), Hapus (opsional) |
| `UserMessageBubble` | Bubble transparan dengan border; `CachedNetworkImage` untuk avatar; tombol aksi kecil: Salin, Edit (hanya pesan terakhir), Hapus |
| `ChatAppBar` | `PreferredSizeWidget` height 56; border bottom; avatar profil dengan border `AppColors.primary` 2px |

**Widget Komponen Drawer (`widgets/drawer/`):**

| Widget | Detail |
|--------|--------|
| `ChatSessionGroupedList` | Pengelompokan: Hari Ini / 7 Hari Terakhir / 30 Hari Terakhir / Lebih Lama (berdasarkan `createdAt`) |
| `ChatSessionTile` | `AnimatedContainer` 150ms untuk state aktif; `PopupMenuButton` dengan aksi "Ganti Nama" dan "Hapus" (teks merah) |
| `DrawerHeaderNewChat` | Tombol hijau full-width dengan press scale animation 98% |
| `DrawerUserProfile` | Gradient avatar border (`primaryLight` → `primary`); indikator online (titik hijau); tombol logout |
| `DrawerFooterNavigation` | Tombol "Pengaturan" dan "Tentang" |

**Widget Komponen Welcome (`widgets/welcome/`):**

| Widget | Detail Aktual |
|--------|---------------|
| `LogoGlowWidget` | `AnimationController` 3 detik repeat+reverse; glow opacity beranimasikan 0.20–0.40; ikon `Icons.menu_book` ukuran 56, warna `AppColors.primary`; container 112×112 `surfaceDark` sudut 24 |
| `TitleSection` | `Text.rich` + `WidgetSpan`; "Selamat Datang di\n" + **"Qur'an RAG"** dengan `ShaderMask` gradient `primary→primaryLight`; subtitle "Teman bertanya Al-Qur'an" |
| `GoogleSignInButton` | Tombol hijau (`AppColors.primary`) full-width; ikon Google "G" via `CustomPaint _GoogleLogoPainter` (4 path warna putih opacity berbeda); press animation scale 0.98 |
| `EmailSignInButton` | Tombol transparan dengan border; ikon `Icons.mail_outlined`; label "Masuk / Daftar"; press animation scale 0.98 |
| `ImageGridDecoration` | 3 gambar dari Google CDN; opacity keseluruhan 0.60; item tengah digeser `+16px` ke bawah via `Transform.translate`; height 96px; fallback icon jika gagal load |
| `TermsText` | Teks statis "Dengan melanjutkan, Anda menyetujui Ketentuan Layanan & Kebijakan Privasi kami." ukuran 12, warna `textMuted` |

Palet warna utama dengan skema **Charcoal + Emerald Green + Sage Green**:

| Peran | Warna | Hex |
|-------|-------|-----|
| Primary (aksen) | Emerald Green | `#10B981` (emerald-500) |
| Background Dark | Charcoal Deep | `#1A1A2E` |
| Surface Dark | Charcoal Surface | `#16213E` |
| Bubble AI | Sage Green Gelap | `#2D4A3E` |
| Bubble User | Emerald Dark | `#065F46` (emerald-800) |
| Font | Inter (Google Fonts) | Semua ukuran teks |

Default `ThemeMode.dark` dikonfirmasi di `main.dart`.

#### 3.5.3 Alur Data Frontend (Sequence)

```
User mengetik pertanyaan di ChatInputComposer
          │
          ▼
ChatViewModel.sendMessage(pertanyaan)
    │
    ├── [1] Tambah UserMessageBubble ke state (tampil langsung)
    ├── [2] Tambah placeholder AiMessageBubble (isStreaming=true)
    ├── [3] AuthService.getIdToken() → Firebase token
    │
    ▼
NlpService.streamAsk(pertanyaan, riwayat, token)
    │
    ▼
POST /api/ask/stream (Backend)
    │
    ├── Event "referensi" → ViewModel update AiReferenceCard
    ├── Event "token"     → ViewModel append ke AiMessageBubble
    ├── ... (berulang)
    └── Event "done"      → ViewModel set isStreaming=false
                │
                ▼
        FirestoreService.appendMessage(sessionId, message)
        (Simpan ke Firestore setelah selesai)
```

#### 3.5.4 Struktur Penyimpanan Firestore

Sesuai masukan Penguji II (mekanisme penyimpanan data di arsitektur mobile), dikonfirmasi dari `firestore_service.dart`:

```
Firestore Structure (Aktual):
users/
  {uid}/                           ← Dokumen profil pengguna
    uid: String
    email: String
    displayName: String
    photoURL: String
    provider: String               ← "google.com" / "password" / "unknown"
    createdAt: Timestamp
    lastLogin: Timestamp           ← Di-update setiap login

    chat_sessions/                 ← Sub-koleksi sesi percakapan
      {sessionId}/
        id: String
        title: String              ← Auto-set dari 25 karakter pertama pertanyaan pertama
        createdAt: Timestamp       ← Digunakan untuk ordering (descending)
        messages: Array<Message>   ← List pesan disimpan sebagai array dalam dokumen
          [
            {
              id: String,
              text: String,
              sender: "user" | "ai",
              timestamp: millisecondsSinceEpoch (int),
              verseReferences: [...] | null
            }
          ]
```

**Catatan implementasi penting:**
- Sub-koleksi bernama `chat_sessions` (bukan `sessions`)
- Pesan disimpan sebagai **array** dalam satu dokumen sesi (bukan sub-koleksi terpisah per pesan) — efisien untuk read, tetapi perlu diperhatikan batasan ukuran dokumen Firestore (1MB)
- `saveUserProfile()` menggunakan logika upsert: user baru → `set()`, user lama → `update()` hanya field `lastLogin`
- `loadChatSessions()` diurutkan `descending: true` by `createdAt` → sesi terbaru muncul pertama di drawer
- Penyimpanan bersifat **non-blocking** — `_saveSessionToFirestore()` dipanggil dengan `.catchError()` tanpa `await`, UI tidak menunggu
- **Offline** tidak didukung (requires internet untuk query backend)

#### 3.5.5 Pengujian Frontend — `test/`

| File Test | Grup | Cakupan Kunci |
|-----------|------|---------------|
| `message_model_test.dart` | `VerseReference` (4 test), `MessageModel` (6 test), `ChatSession` (5 test) | `fromJson`/`toJson` round-trip; field kosong → default; `ayat` int → String; `sender` encoding; `title`/`messages` mutable |
| `nlp_service_test.dart` | Response 200, Error Codes, Network Errors, Request Body, NlpException | Parse jawaban; error code → exception tepat; `chatHistory` kosong tidak dikirim |
| `chat_viewmodel_test.dart` | Session CRUD, Confirm Delete, currentChat, Edit Message, Delete Message, Send Message, Regenerate, Chat History, Error Handling, Edge Cases | **Session CRUD** (create/switch/rename/delete/clearAll); **lazy edit** (pesan BELUM dihapus sampai sendMessage); **delete** (user+AI pair vs AI saja); **sendMessage** (auto-title 25 char, 401→requiresReLogin, NlpCancelledException→"Response dihentikan.", fallback error); **regenerate** (hapus AI → kirim ulang); **history** (dikirim ke NlpService, kosong di pertanyaan pertama); **edge cases** (switchSession/createNew/deleteSession membatalkan edit mode) |

Cara jalankan:
```bash
flutter test                        # semua test
flutter test test/models/           # model saja
flutter test test/services/         # NlpService saja
flutter test test/viewmodels/       # ViewModel saja
```

### 3.6 Spesifikasi Teknis — Data Pipeline

#### 3.6.1 Sumber Data

**API Quran Kemenag** (`https://quran-api.lpmqkemenag.id/api-alquran`) dikelola LPMQ. Memerlukan token autentikasi dari file `.env` (`KEMENAG_API_TOKEN`). Data per ayat mencakup:

| Field API | Nama Internal | Keterangan |
|-----------|---------------|------------|
| `terjemah` | `terjemahan` | Terjemahan Bahasa Indonesia (Edisi 2019) |
| `teks` (tafsir) | `tafsir_wajiz` | Tafsir ringkas dari endpoint tafsir |
| `tahlili` | `tafsir_tahlili` | Tafsir panjang (raw HTML, dibersihkan) |
| `teks_msi_usmani` | `teks_arab` | Teks Arab standar Rasm Usmani |
| `teks` (ayat) | `transliterasi` | Transliterasi Latin |
| `teks_foot` | `catatan_kaki` | Catatan kaki terjemahan |
| `juz`, `halaman` | `juz`, `halaman` | Posisi ayat |

#### 3.6.2 Alur Data Pipeline (Aktual — 3 Script)

```
[ingestion.py]   ← Step 1: Akuisisi data dari API Kemenag
      │
      ├── Load KEMENAG_API_TOKEN dari .env
      ├── GET /surah/local/1/114 → metadata 114 surah
      ├── Untuk setiap surah (start_surah..114):
      │   ├── GET /ayat/local/{surah_num} → semua ayat
      │   ├── Untuk setiap ayat:
      │   │   ├── GET /ayat/local/tafsir/{ayat_global_id} (retry 3x, timeout 10s)
      │   │   └── bersihkan_html(tahlili) → strip tag HTML
      │   ├── Checkpoint: simpan JSON per surah ke quran_hybrid_dataset.json
      │   └── time.sleep(1) antar ayat (menghormati rate limit server)
      │
      ├── AUTO-RESUME: baca file JSON lama → cek anomali (tafsir kosong)
      │   → hapus data dari surah bermasalah → lanjutkan dari sana
      └── Output: quran_hybrid_dataset.json (±6.236 record)

          │
          ▼

[document_builder.py]  ← Step 2: Cleansing + build dokumen
      │
      ├── REQUIRED_FIELDS validation: skip entry dengan field wajib kosong
      │   (surah, ayat, nama_surah, teks_arab, terjemahan, tafsir_wajiz, tafsir_tahlili)
      │
      ├── extract_thematic_keywords(): bangun string "Surah {nama} ({arti}) [{kategori}]"
      │   untuk memperkaya semantik page_content
      │
      ├── Chunking tafsir_tahlili (jika > 1500 karakter):
      │   RecursiveCharacterTextSplitter(
      │     chunk_size=1500, chunk_overlap=200,
      │     separators=["\n\n", "\n", ". ", "، ", ", ", " "]
      │   )
      │
      ├── Build page_content per chunk:
      │   "passage: Terjemahan: {terjemahan}
      │    Tema: {keywords}
      │    Tafsir Ringkas: {tafsir_wajiz}
      │    Tafsir Tahlili: {chunk}"
      │   (prefix "passage: " WAJIB untuk model multilingual-e5-base)
      │
      ├── UUID deterministik:
      │   uuid5(NAMESPACE_DNS, "quran-{surah}-{ayat}-c{chunk_idx}")
      │
      └── Output: List[{page_content, metadata, point_id}]

          │
          ▼

[chunking.py]  ← Step 3: Embedding + Upload ke Qdrant
      │
      ├── Baca quran_hybrid_dataset.json → panggil build_documents()
      │
      ├── PROGRESS TRACKING: chunking_progress.json
      │   → resume dari batch terakhir jika terhenti
      │
      ├── Muat model: intfloat/multilingual-e5-base (CPU, normalize=True)
      │
      ├── Koneksi Qdrant (timeout=120s)
      │   Jika uploaded==0: DELETE collection lama → CREATE baru
      │   HNSW Config: m=32, ef_construct=200, full_scan_threshold=10000
      │
      ├── Upload dalam BATCH_SIZE=64 dokumen:
      │   ├── embed_documents(texts) → vektor 768 dimensi
      │   ├── upsert ke collection quran_hybrid_collection
      │   └── save_progress(count) setelah tiap batch berhasil
      │
      └── clear_progress() setelah semua selesai
```

#### 3.6.3 Konstanta Konfigurasi Data Pipeline

| Konstanta | Nilai | File | Keterangan |
|-----------|-------|------|------------|
| `CHUNK_SIZE` | `1500` | `document_builder.py` | Karakter per chunk tafsir tahlili |
| `CHUNK_OVERLAP` | `200` | `document_builder.py` | Overlap antar chunk |
| `BATCH_SIZE` | `64` | `chunking.py` | Dokumen per batch upload |
| `EMBEDDING_DIM` | `768` | `chunking.py` | Dimensi vektor e5-base |
| `HNSW m` | `32` | `chunking.py` | Konektivitas HNSW (lebih tinggi = recall lebih baik) |
| `HNSW ef_construct` | `200` | `chunking.py` | Kualitas index saat build |
| `API_URL` | `https://quran-api.lpmqkemenag.id/api-alquran` | `ingestion.py` | Endpoint Kemenag |
| `sleep_per_ayat` | `1s` | `ingestion.py` | Rate limiting ke server Kemenag |
| `tafsir_retry` | `3x` | `ingestion.py` | Max retry per ayat jika API lambat |

#### 3.6.4 Metadata Schema di Qdrant (Dikonfirmasi dari `document_builder.py`)

| Field | Tipe | Sumber | Digunakan Oleh |
|-------|------|--------|----------------|
| `surah` | int | API Kemenag | RAGService, response |
| `ayat` | int | API Kemenag | RAGService, response |
| `juz` | int | API Kemenag | Metadata |
| `halaman` | int | API Kemenag | Metadata |
| `nama_surah` | str | API Kemenag | RAGService, UI |
| `arti_surah` | str | API Kemenag | page_content keywords |
| `kategori_surah` | str | API Kemenag | page_content keywords |
| `teks_arab` | str | API Kemenag | LLM context, UI (`AiReferenceCard`) |
| `transliterasi` | str | API Kemenag | LLM context, UI |
| `terjemahan` | str | API Kemenag | LLM context, UI, **di-embed** |
| `catatan_kaki` | str | API Kemenag | Metadata |
| `tafsir_wajiz` | str | API Kemenag | LLM context, **di-embed** |
| `tafsir_tahlili` | str | API Kemenag | LLM context (TIDAK di-embed) |
| `chunk_index` | int | `document_builder.py` | Deduplikasi di RAGService |
| `total_chunks` | int | `document_builder.py` | Completeness check |

### 3.7 Spesifikasi Teknis — Evaluation

#### 3.7.1 Dataset Evaluasi (`eval_dataset.json`)

Dataset berisi **25 kasus uji** gold standard yang telah didefinisikan secara eksplisit:

| Kategori | Jumlah | Tipe | Contoh Topik |
|----------|--------|------|--------------|
| Akidah | 5 | Positif (harus dijawab) | Hari Pembalasan, Keesaan Allah, Takdir |
| Ibadah | 5 | Positif | Shalat, Puasa, Zakat, Haji, Doa |
| Akhlak | 4 | Positif | Berbakti Orang Tua, Kejujuran, Syukur, Sabar |
| Kisah | 3 | Positif | Nabi Musa, Nabi Ibrahim, Kaum 'Ad |
| Hukum | 3 | Positif | Riba, Keadilan, Larangan Membunuh |
| **Penolakan** | **5** | **Negatif (harus ditolak)** | Pemrograman, Politik, Sains, Kuliner, Matematika |
| **Total** | **25** | | |

Format setiap kasus uji:
```json
{
  "id": 1,
  "kategori": "akidah",
  "topik": "Hari Pembalasan",
  "pertanyaan": "Apa yang dimaksud dengan hari pembalasan dalam Al-Qur'an?",
  "jawaban_referensi": "Hari pembalasan (Yaumiddin)...",
  "should_answer": true
}
```
Kasus penolakan: `jawaban_referensi: ""` dan `should_answer: false`.

#### 3.7.2 Alur `run_evaluation.py`

Script menerima argumen CLI untuk fleksibilitas penggunaan:

| Argumen | Default | Deskripsi |
|---------|---------|-----------|
| `--api-url` | `http://localhost:8000` | URL backend API |
| `--skip-deepeval` | `false` | Lewati evaluasi DeepEval |
| `--skip-bertscore` | `false` | Lewati evaluasi BERTScore |
| `--auth-token` | `""` | Firebase ID Token jika AUTH_ENABLED=true |
| `--eval-model` | `gemini/gemini-2.0-flash` | Model evaluator DeepEval |

```
[1] Load eval_dataset.json (25 kasus)
[2] Untuk setiap kasus positif (should_answer=true):
    a. POST /api/ask → catat jawaban_llm, referensi, skor_tertinggi
    b. DeepEval:
       → Faithfulness(actual_output, retrieval_context)
       → AnswerRelevancy(actual_output, input)
    c. BERTScore:
       → score(jawaban_llm, jawaban_referensi, lang="id")
       → hasilkan: Precision, Recall, F1
[3] Untuk setiap kasus negatif (should_answer=false):
    → Cek apakah sistem menolak menjawab (Negative Rejection Rate)
[4] Aggregasi semua hasil
[5] Simpan ke results/:
    ├── hasil_evaluasi_YYYYMMDD_HHMMSS.csv
    ├── deepeval_detail_YYYYMMDD_HHMMSS.csv
    ├── bertscore_detail_YYYYMMDD_HHMMSS.csv
    └── ringkasan_metrik_YYYYMMDD_HHMMSS.csv
```

#### 3.7.3 Metrik Evaluasi, Interpretasi & Target Minimum

| Metrik | Framework | Interpretasi | Target Minimum |
|--------|-----------|--------------|----------------|
| **Faithfulness** | DeepEval | Seberapa faithful jawaban ke konteks ayat (0–1); mengukur halusinasi secara langsung | **≥ 0.70** |
| **Answer Relevancy** | DeepEval | Seberapa relevan jawaban terhadap pertanyaan (0–1) | **≥ 0.70** |
| **BERTScore F1** | BERTScore | Harmonic mean Precision-Recall; kesamaan semantik vs. gold standard | **≥ 0.50** |
| **BERTScore Precision** | BERTScore | Ketepatan makna jawaban vs. referensi | — |
| **BERTScore Recall** | BERTScore | Kelengkapan makna jawaban vs. referensi | — |
| **Negative Rejection Rate** | Custom | % pertanyaan non-Qur'an yang berhasil ditolak | **100%** |

**Catatan Negative Rejection Rate:** Metrik keempat ini bersifat kritis secara teologis — sistem **tidak boleh** menjawab pertanyaan yang sama sekali tidak berkaitan dengan Al-Qur'an. Target 100% bukan aspirasi, melainkan persyaratan minimum. Didukung oleh 5 kasus negatif di `eval_dataset.json` (kategori: pemrograman, politik, sains, kuliner, matematika).

### 3.8 Mekanisme Deployment

Sesuai masukan Penguji II (gambaran deployment & state diagram):

**`docker-compose.yml` — Konfigurasi Aktual:**

```yaml
services:
  qdrant:
    image: qdrant/qdrant:v1.13.2          # versi spesifik, bukan latest
    container_name: quran-qdrant
    ports:
      - "6333:6333"                        # REST API Qdrant
      - "6334:6334"                        # gRPC Qdrant
    volumes:
      - qdrant_data:/qdrant/storage        # persistent storage
    environment:
      - QDRANT__SERVICE__GRPC_PORT=6334
    restart: unless-stopped
    healthcheck:                           # backend hanya start jika Qdrant sehat
      test: ["CMD-SHELL", "bash -c 'echo > /dev/tcp/localhost/6333'"]
      interval: 10s
      timeout: 5s
      retries: 5

  backend:
    build:
      context: ./backend
      dockerfile: Dockerfile
    container_name: quran-backend
    ports:
      - "8000:8000"
    env_file:
      - ./apps/backend/.env                     # secrets via env file, bukan hardcode
    environment:
      - QDRANT_URL=http://qdrant:6333      # override ke Docker internal network
      - AUTH_ENABLED=true
    depends_on:
      qdrant:
        condition: service_healthy         # tunggu healthcheck Qdrant lulus
    restart: unless-stopped
    volumes:
      - ./apps/backend/firebase-credentials.json:/app/firebase-credentials.json:ro

volumes:
  qdrant_data:
    driver: local
```

**Diagram Topologi:**

```
DEVELOPMENT:
┌──────────────────────────────────────────┐
│  Developer Machine (AMD Ryzen 3 5300U)   │
│  ├── apps/backend/         (python lokal)     │
│  ├── Qdrant          (Docker container)  │
│  └── apps/frontend/       (Android emulator) │
└──────────────────────────────────────────┘

PRODUKSI (docker-compose up --build):
┌──────────────────────────────────────────────────────────────┐
│  Host Machine                                                │
│                                                              │
│  Container: quran-backend (FastAPI+Uvicorn)                  │
│  Port ekspor: 8000 → publik                                  │
│  Env: QDRANT_URL=http://qdrant:6333 (internal Docker)        │
│        ↕ depends_on + healthcheck                            │
│  Container: quran-qdrant (Qdrant v1.13.2)                    │
│  Port ekspor: 6333, 6334 → publik (opsional, bisa dibatasi) │
│  Volume: qdrant_data (persistent, survive restart)           │
└──────────────────────────────────────────────────────────────┘

FRONTEND:
  flutter build apk --release → APK distribusi langsung / Play Store

FIREBASE (managed cloud):
  Firebase Auth + Firestore → konfigurasi di firebase_options.dart
```

**State Diagram Deployment:**

```
[Development] → [Unit Tests Pass] → [Integration Tests Pass]
                                              │
                                              ▼
                                    [Build Docker Image]
                                    (docker compose build)
                                              │
                                              ▼
                                    [docker compose up -d]
                                    Qdrant starts first →
                                    healthcheck passes →
                                    backend starts
                                              │
                                              ▼
                                    [GET /health → status: ok?]
                                    ├── Ya  → [Produksi Aktif]
                                    └── Tidak → [Lihat logs / Rollback]
```

**Cara Menjalankan:**
```bash
# Jalankan semua service (build + start)
docker compose up --build

# Background mode
docker compose up --build -d

# Cek status
docker compose ps

# Lihat log backend
docker compose logs backend -f
```

### 3.9 Konfigurasi Logging

```
Format  : %(asctime)s │ %(levelname)-8s │ %(name)s │ %(message)s
Level   : INFO
Output  : stdout (terminal / container logs)
```

Event penting yang selalu dicatat: startup/shutdown, inisialisasi service, setiap pertanyaan masuk (UID + 80 karakter), hasil LLM primary/fallback, penolakan score gate (skor aktual), kegagalan token Firebase (WARNING), unhandled exception (ERROR).

---

<a name="analisis"></a>
# BAGIAN 4 — Analisis, Evaluasi & Problem Solving Proyek

---

### 4.1 Kekuatan Sistem

| Kekuatan | Detail |
|----------|--------|
| Pipeline RAG solid | End-to-end: ingestion → chunking → embedding → retrieval → score gate → generation |
| Mitigasi halusinasi berlapis | Score gate (0.80) + grounded prompt + negative rejection = 3 lapisan |
| Async sepenuhnya di backend | Tidak ada blocking di event loop — skala I/O-bound optimal |
| Test coverage luas | 10 file test backend (2 tier: unit+mock & integration real); 3 file test frontend |
| MVVM + Provider rapi di frontend | Provider `^6.1.2` sebagai state management; pemisahan bersih View/ViewModel/Service |
| Fallback LLM | Degraded gracefully saat Gemini primary gagal |
| Data sumber resmi | Kemenag RI (LPMQ) = legitimasi teologis tertinggi yang tersedia |
| Dataset evaluasi terstruktur | 25 kasus uji (20 positif + 5 negatif), 5 kategori, 4 metrik terukur |
| Negative Rejection Rate | 5 kasus negatif eksplisit di eval_dataset.json — target 100% rejection |

### 4.2 Identifikasi Masalah & Solusi

#### Issue #1 — Perubahan LLM: Proposal (OpenAI) vs. Implementasi (Gemini)

**Kondisi:** Proposal menyebut OpenAI GPT-3.5/4.0, implementasi menggunakan Google Gemini.

**Solusi:** Tambahkan sub-bab "Perubahan dari Proposal" di Bab III laporan. Justifikasi: biaya lebih efisien, dukungan Bahasa Indonesia lebih baik, fallback dalam ekosistem yang sama, tidak memerlukan VPN.

---

#### Issue #2 — Threshold 0.80 Perlu Justifikasi Empiris

**Kondisi:** Nilai 0.80 diset sebagai konstanta tanpa eksperimen.

**Solusi:** Jalankan ablation study kecil — evaluasi dengan threshold 0.70, 0.75, 0.80, 0.85 dan bandingkan Faithfulness vs. tingkat rejection. Dokumentasikan hasilnya sebagai justifikasi pemilihan nilai 0.80.

---

#### Issue #3 — Protokol UAT Pakar Belum Terdefinisi Formal

**Kondisi:** UAT dengan pakar disebut di proposal namun protokol formal belum ada.

**Solusi:** Rekrut minimal 2–3 pakar Al-Qur'an dari latar belakang berbeda (NU, Muhammadiyah). Buat kuesioner UAT terstruktur yang menilai: (a) keakuratan tafsir, (b) kesesuaian dengan sumber Kemenag RI, (c) tidak adanya konten menyesatkan, (d) penerimaan lintas mazhab.

---

#### Issue #4 — Risiko Kehilangan Data Saat Firestore Write Gagal

**Kondisi:** Jika Flutter crash atau koneksi putus sebelum pesan di-persist ke Firestore, riwayat hilang.

**Solusi:** Implementasikan optimistic local state (simpan dulu di memori ViewModel), persist ke Firestore setelah LLM selesai merespons, dan tambahkan retry logic jika Firestore write gagal.

---

#### Issue #5 — Tidak Ada Idempotency Check di `ingestion.py`

**Kondisi:** Jika `ingestion.py` dijalankan ulang, dapat terjadi duplikasi vektor di Qdrant.

**Solusi:**
```python
if client.collection_exists(collection_name):
    count = client.count(collection_name)
    if count.count > 0:
        logger.warning("Collection sudah berisi %d vektor.", count.count)
        # Tambahkan --force-recreate flag untuk rebuild
```

---

#### Issue #6 — Tidak Ada CI/CD Pipeline

**Kondisi:** Belum ada automated testing yang berjalan konsisten di setiap push.

**Solusi Minimal (GitHub Actions):**
```yaml
# .github/workflows/test.yml
on: [push, pull_request]
jobs:
  test-backend:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - run: pip install -r apps/backend/requirements.txt
      - run: pytest apps/backend/app/tests/ -v --tb=short
```

---

#### Issue #7 — Postman Collection Belum Ada

**Kondisi:** Dokumentasi REST API via Postman belum eksplisit dibuat.

**Solusi:** Import `http://localhost:8000/openapi.json` ke Postman → tambahkan contoh request untuk semua skenario → export sebagai `QuranRAG.postman_collection.json` → sertakan sebagai lampiran laporan TA.

---

#### Issue #8 — `_productionUrl` Masih Placeholder

**Kondisi:** `ApiConfig._productionUrl = 'https://api.example.com'` — masih TODO, belum diisi URL server produksi aktual.

**Solusi:** Sebelum demo/sidang, update `api_config.dart` dengan IP atau domain server deployment yang sebenarnya, dan set `isProduction = true`. Untuk demo lingkungan lokal, cukup pastikan `_mobileDevUrl` berisi IP lokal yang benar (`192.168.0.101:8000`) dan perangkat Android terhubung ke jaringan yang sama.

---

#### Issue #9 — KRITIS: Retrieval Failure untuk Query Nama Surah Spesifik

**Kondisi:** Saat query mengandung nama surah spesifik (misal: "Apa isi Surah Al-Fatihah?"), sistem mengembalikan ayat dari surah yang tidak relevan (misal: Surah Yunus). Ini adalah **Retrieval Failure**, bukan LLM Failure.

**Root Cause:**
- Nama surah hanya muncul sekali dalam `page_content` sehingga bobotnya rendah dalam vektor.
- Surah panjang (Yunus, Al-Baqarah) menghasilkan lebih banyak vektor daripada surah pendek (Al-Fatihah 7 ayat), menyebabkan dominasi statistik dalam similarity search.
- Model multilingual-e5-base dioptimalkan untuk semantic similarity, bukan named entity lookup — query "Al-Fatihah" bisa diinterpretasikan sebagai konsep "pembukaan" yang relevan dengan banyak surah.

**Solusi — Phase 1 (Wajib, 1–2 hari):**
1. Ubah `document_builder.py`: tambahkan identifier eksplisit di awal page_content + ulangi nama surah 3x secara inline
2. Hapus chunking tafsir tahlili → 1 dokumen per ayat (bukan per chunk)
3. Rebuild seluruh Qdrant collection
4. Tambahkan threshold adaptif di `rag_service.py` — 0.60 untuk query nama surah, 0.80 untuk query tematik

**Solusi — Phase 2 (Dianjurkan, 3–5 hari):**
5. Tambahkan `detect_surah_from_query()` + metadata filter Qdrant di `embedding_service.py`
6. Bangun `SURAH_NAME_MAP` lengkap untuk 114 surah + variasi penulisan

**Referensi Detail:** Lihat dokumen `rag_retrieval_analysis.md` — berisi diagnosa lengkap, eksperimen verifikasi, kode implementasi perbaikan, dan 10 test case wajib lulus.

---

Sesuai pertanyaan Penguji II — sistem ini menonjolkan apa:

| Dimensi | Prioritas | Justifikasi |
|---------|-----------|-------------|
| **Akurasi / Faithfulness** | ★★★★★ | Domain keagamaan tidak toleran terhadap informasi palsu |
| **Relevansi Jawaban** | ★★★★★ | Jawaban harus menjawab inti pertanyaan |
| **Keandalan (Zero Hallucination)** | ★★★★★ | Score gate + grounded prompt = anti-halusinasi |
| **Keamanan Data** | ★★★★☆ | Firebase Auth + HTTPS + rate limiting |
| **Kecepatan / Latensi** | ★★★☆☆ | Toleransi 5–10 detik demi akurasi (konfirmasi survei) |
| **Skalabilitas** | ★★★☆☆ | Docker + Qdrant memadai untuk skala penelitian |
| **Bandwidth** | ★★☆☆☆ | Text-based API ringan |

---

<a name="sidang"></a>
# BAGIAN 5 — Respons terhadap Catatan Sidang Proposal

---

### 5.1 Masukan Penguji I — Pak Noor Falih

| No | Masukan | Status | Implementasi / Rencana |
|----|---------|--------|------------------------|
| 1 | Pengujian pakar mempertimbangkan perbedaan referensi tafsir antar mazhab | 🔲 Perlu ditambahkan | Rekrut pakar dari latar berbeda; kuesioner UAT terstruktur; catat latar belakang pakar di laporan |
| 2 | Pengujian evaluasi & validasi teologis | 🔲 Perlu ditambahkan | Skenario UAT khusus validasi teologis; minimal 3 ahli |
| 3 | Target pengguna diperjelas | ✅ Sudah ada | Mahasiswa Muslim Pulau Jawa, ~8,1 juta populasi, minimum 100 responden (Slovin e=10%) |
| 4 | Mekanisme fallback REST API | ✅ Sudah diimplementasikan | Gemini 2.5 Flash → Gemini 2.0 Flash → FALLBACK_MESSAGE statis (TRD 3.4.4) |

### 5.2 Masukan Penguji II — Pak Panji Muslim

| No | Masukan | Status | Implementasi / Rencana |
|----|---------|--------|------------------------|
| 1 | Diagram grounded generation/negative rejection | ✅ Ada di dokumen ini | Diagram alur pipeline RAG step-by-step (TRD 3.4.3), Score Gate eksplisit di step [6] |
| 2 | Testing strategy (unit test, integration test) | ✅ Sudah diimplementasikan | 10 file test backend (TRD 3.4.8); 3 file test frontend |
| 3 | Autentikasi, otorisasi, error handling, dokumentasi REST API, fallback | ✅ Sudah diimplementasikan | Firebase Auth, global exception handler di `main.py`, Swagger di `/docs`, fallback chain (TRD 3.4.4) |
| 4 | Rate limiter | ✅ Sudah diimplementasikan | SlowAPI 10 req/menit per IP |
| 5 | Mekanisme penyimpanan data di arsitektur mobile Flutter | ✅ Ada di dokumen ini | Firestore per-user sessions (TRD 3.5.4), sequence diagram alur data (TRD 3.5.3) |
| 6 | Justifikasi cosine similarity (referensi Yahadi et al.) | ✅ Ada di dokumen ini | Justifikasi lengkap 4 alasan teknis (TRD 3.4.2) |
| 7 | Backup plan LLM/fallback mechanism | ✅ Sudah diimplementasikan | Cloud fallback Gemini 2.5 → 2.0 → statis. Hardware developer (Ryzen 3 5300U) tidak memadai untuk LLM lokal |
| 8 | Sistem menonjol di dimensi apa? | ✅ Ada di dokumen ini | Akurasi & Faithfulness — matriks prioritas di Bagian 4.3 |
| 9 | Dokumentasi prinsip software (SRP, code quality, design pattern, dll.) | ✅ Ada di dokumen ini | TRD 3.3.3 tabel prinsip software engineering |
| 10 | Mekanisme deployment sistem (state) | ✅ Ada di dokumen ini | TRD 3.8 state diagram deployment |
| 11 | Dokumentasi REST API / Postman | 🔲 Perlu ditambahkan | Export dari Swagger → import Postman → lampiran TA |

---

<a name="lampiran"></a>
# BAGIAN 6 — Lampiran & Referensi

---

### 6.1 Glosarium

| Istilah | Definisi |
|---------|----------|
| **RAG** | Retrieval-Augmented Generation — menggabungkan pencarian dokumen dengan generasi teks LLM |
| **Hallucination** | LLM menghasilkan informasi tampak meyakinkan namun faktanya salah atau tidak ada |
| **Grounded Generation** | Jawaban LLM sepenuhnya berbasis konteks yang diberikan, bukan pengetahuan internal |
| **Negative Rejection** | Sistem menolak menjawab secara sopan jika konteks tidak relevan |
| **Score Gate** | Blokir request ke LLM jika skor similarity di bawah threshold |
| **Embedding** | Representasi numerik (vektor) teks yang menangkap makna semantik |
| **Cosine Similarity** | Metrik jarak antar vektor (0–1); semakin tinggi semakin mirip semantik |
| **HNSW** | Hierarchical Navigable Small World — algoritma indexing vektor efisien |
| **SSE** | Server-Sent Events — streaming data satu arah dari server ke klien |
| **MVVM** | Model-View-ViewModel — pola arsitektur UI yang memisahkan logika dari tampilan |
| **Faithfulness** | Metrik: seberapa faithful jawaban AI ke sumber yang di-retrieve |
| **Answer Relevancy** | Metrik: seberapa relevan jawaban terhadap pertanyaan |
| **BERTScore** | Metrik evaluasi semantik via embeddings BERT (Precision, Recall, F1) |
| **Structural Chunking** | Pemecahan dokumen berbasis unit semantik (per ayat), bukan karakter |
| **Hybrid Embedding** | Data yang di-embed berbeda dari data yang disimpan sebagai payload metadata |
| **UAT** | User Acceptance Testing — pengujian oleh pengguna target atau ahli domain |
| **LPMQ** | Lajnah Pentashihan Mushaf Al-Qur'an (pengelola API Kemenag) |
| **Tafsir Wajiz** | Tafsir ringkas Al-Qur'an |
| **Tafsir Tahlili** | Tafsir panjang/analitik Al-Qur'an |

### 6.2 Keputusan Desain & Justifikasi

| Keputusan | Pilihan | Alternatif | Alasan |
|-----------|---------|------------|--------|
| LLM | Google Gemini | OpenAI GPT-4, Llama | Biaya efisien, Bahasa Indonesia kuat, cloud (tidak butuh GPU lokal), fallback dalam ekosistem sama |
| Embedding | multilingual-e5-base | OpenAI embedding, BGE | Multilingal (ID+AR+EN), lokal di CPU, gratis |
| Vector DB | Qdrant | Pinecone, ChromaDB, FAISS | Self-hosted, HNSW, open-source, metadata payload kaya |
| Auth | Firebase | Auth0, JWT custom | Integrasi native Flutter, Google OAuth + Email |
| Riwayat Sesi | Firestore | SQLite lokal, backend custom | Cloud sync, per-user, terintegrasi Firebase Auth |
| Similarity Metric | Cosine Similarity | Euclidean, dot product | Independen panjang teks, optimal untuk vektor ternormalisasi |
| Threshold | 0.80 | 0.70, 0.75, 0.85 | Domain keagamaan = presisi tinggi; toleransi halusinasi sangat rendah |
| Chunking | Structural (per ayat) | Character split, sentence split | Ayat = unit semantik utuh yang tidak boleh dipotong sembarangan |
| Deployment | Docker Compose | Kubernetes, manual | Skala penelitian; sederhana dan reproducible |

### 6.3 Referensi Penelitian Terdahulu

| # | Penulis | Judul | Relevansi |
|---|---------|-------|-----------|
| 1 | Lewis et al. (2021) | RAG for Knowledge-Intensive NLP Tasks | Fondasi metode RAG |
| 2 | Mohammed et al. (2025) — Aftina | Stability & anti-hallucination in Islamic fatwa via LLM+RAG | Re-ranker untuk faithfulness |
| 3 | Asl & Minaei-Bidgoli (2025) — FARSIQA | Faithful & Advanced RAG for Islamic QA | Iterative RAG, Negative Rejection 97% |
| 4 | Yatabri et al. — GPT-4 Quran QA | QA Al-Qur'an dengan GPT-4 | Halusinasi 15%, UAT 90.28%, DeepEval |
| 5 | Khalila et al. (2025) | RAG in Quranic Studies: 13 LLM | Benchmarking model size vs. faithfulness |
| 6 | Ahadi et al. (2025) | RAG Web-Based QA for Fiqh Books | LangChain Indonesia |
| 7 | Azarmi & Vestal (2023) | Vector Search for Practitioners with Elastic | Cosine similarity, vector DB |
| 8 | Yahadi et al. | (referensi cosine similarity — diminta penguji) | Justifikasi metrik cosine similarity |

### 6.4 Status Iterasi Dokumen

| Iterasi | Sumber Data Baru | Status | Perubahan Utama |
|---------|-----------------|--------|-----------------|
| v0.1 | `apps/backend/` | ✅ Selesai | Dokumen awal — hanya backend |
| v1.0 | `apps/frontend/` + `apps/data_pipeline/` + `apps/evaluation/` + Proposal PDF + Catatan Sidang | ✅ Selesai | Dokumen komprehensif penuh, semua folder, respons lengkap catatan sidang |
| v1.1 | `docker-compose.yml` + seluruh file test backend + `pubspec.yaml` + `eval_dataset.json` + `apps/evaluation/README.md` | ✅ Selesai | Docker-compose aktual, frontend stack dikonfirmasi (Provider), target metrik evaluasi eksplisit, dataset 25 kasus, testing 2-tier |
| v1.5 | `login_view.dart`, `settings_view.dart`, `sidebar_menu.dart`, `chat_viewmodel_test.dart` | ✅ Selesai | Login 2-step dengan auto-register, settings dengan avatar initials fallback, sidebar dengan search bar + About dialog (7 metadata + 6.236 ayat), ChatViewModel test suite komprehensif (40+ test cases, 10 grup) |
| v1.6 | Analisis retrieval failure + Issue #9 | ✅ Selesai | Tambahkan Issue #9 (Retrieval Failure nama surah), cross-reference ke `rag_retrieval_analysis.md`, perkuat checklist pra-sidang |
| v1.7 | Konsolidasi dokumen operasional (`docs/roadmaps/implementation_master_playbook_2026-03-30.md`, `docs/roadmaps/next_phase_roadmap_100_percent_2026-03-30.md`, `docs/governance/commenting-guidelines.md`) | ✅ Selesai | Sinkronisasi lintas dokumen dengan `claude.MD`, tambah rekomendasi formal pra-sidang, dan tetapkan `claude.MD` sebagai satu sumber kebenaran |
| v1.8 | Optimasi prompt-konteks backend + eksekusi ulang uji cepat evaluasi (`llm_service.py`, `rag_service.py`, `test_rag_service.py`, `apps/evaluation/README.md`) | ✅ Selesai | Prompt dipadatkan, konteks/riwayat di-clip agar hemat token, regresi `test_rag_service.py` lulus (`8 passed`), uji cepat pasca-optimasi tercatat |
| v1.9 | Skrip evaluasi A/B + governance change ledger (`apps/evaluation/run_ab_evaluation.py`, `docs/governance/change_ledger.md`, sinkronisasi docs) | ✅ Selesai | Menambah eksperimen A/B endpoint-level dengan output komparatif, memperketat aturan pencatatan perubahan lintas dokumen, dan validasi CLI A/B selesai |
| v1.10 | Rapikan metadata dokumen + finalisasi struktur docs (`claude.MD`, `docs/governance/change_ledger.md`, `docs/roadmaps/*`, `docs/reports/*`) | ✅ Selesai | Menyelaraskan header dokumen dengan status terbaru (April 2026), mengunci referensi struktur `docs/governance`, `docs/roadmaps`, `docs/reports`, dan memperkuat konsistensi audit lintas dokumen |
| v1.11 | Normalisasi bahasa & penamaan Indonesia tahap lanjut (`docs/roadmaps/*`, `docs/governance/*`, `apps/evaluation/README.md`, `claude.MD`) | ✅ Selesai | Menambahkan roadmap/standar bahasa resmi, menormalkan istilah operasional lintas dokumen, dan menyinkronkan status dokumen utama ke versi terbaru |
| v1.12 | Rencana bertahap analisis-debugging-optimasi folder demi folder (`docs/roadmaps/rencana_analisis_review_debugging_optimasi_bertahap_folder_2026-04-01.md`, `claude.MD`) | ✅ Selesai | Menetapkan urutan eksekusi mulai folder paling sedikit file, lengkap dengan template kerja, acceptance, dan definisi selesai global |
| v1.13 | Eksekusi fase C folder docs + normalisasi istilah lintas roadmap/governance (`docs/roadmaps/*`, `docs/governance/commenting-guidelines.md`, `docs/reports/fase_c_docs_review_2026-04-01.md`) | ✅ Selesai | Menuntaskan normalisasi bahasa dokumen aktif, menandai Fase C selesai, dan menambah laporan fase docs |
| v1.14 | Eksekusi fase D folder backend + penguatan guardrail test (`apps/backend/app/tests/test_rag_service.py`, `docs/reports/fase_d_backend_review_2026-04-01.md`, `docs/roadmaps/rencana_analisis_review_debugging_optimasi_bertahap_folder_2026-04-01.md`) | ✅ Selesai | Mengaktifkan kembali 2 unit test backend yang sebelumnya tidak dieksekusi karena salah indentasi, memvalidasi `10 passed`, dan menandai Fase D selesai |
| v1.15 | Eksekusi fase E folder evaluation + hardening interpretasi metrik (`apps/evaluation/eval_core/metrics.py`, `apps/evaluation/eval_core/pipeline.py`, `apps/evaluation/run_ab_evaluation.py`, `docs/reports/fase_e_evaluation_review_2026-04-01.md`) | ✅ Selesai | Menandai `Negative Rejection` sebagai `N/A` saat subset tanpa kasus negatif, menambah warning operasional di pipeline evaluasi, dan menandai Fase E selesai |
| v1.16 | Eksekusi fase F frontend subfase 1 (services + viewmodels) (`apps/frontend/lib/services/nlp_service.dart`, `apps/frontend/lib/viewmodels/chat_viewmodel.dart`, `docs/reports/fase_f_frontend_subfase_1_review_2026-04-01.md`) | ✅ Selesai (Subfase 1) | Menutup potensi resource leak lifecycle request HTTP, memvalidasi `flutter analyze` bersih dan `49 tests passed`, serta mencatat progres Fase F tanpa menutup subfase views/widgets |
| v1.17 | Eksekusi fase F frontend subfase 2 (views/widgets) + penutupan fase (`apps/frontend/lib/views/widgets/chat/chat_input_composer.dart`, `apps/frontend/lib/views/widgets/sidebar_menu.dart`, `docs/reports/fase_f_frontend_subfase_2_review_2026-04-01.md`) | ✅ Selesai | Menguatkan lifecycle listener widget dan guard async logout, memvalidasi `flutter analyze` bersih dan `65 tests passed`, serta menutup Fase F sesuai roadmap |
| v1.18 | Rekap final lintas fase A–F + penutupan operasional (`docs/reports/rekap_final_fase_a_f_2026-04-01.md`, `docs/roadmaps/rencana_analisis_review_debugging_optimasi_bertahap_folder_2026-04-01.md`, `docs/governance/change_ledger.md`) | ✅ Selesai | Menyatukan hasil seluruh fase ke satu ringkasan penutupan yang menegaskan bukti validasi, traceability, dan status completion end-to-end |
| v1.19 | Evaluasi no-limit token + build APK release (`apps/evaluation/eval_core/*`, `apps/evaluation/README.md`, `docs/reports/evaluasi_no_limit_dan_build_apk_2026-04-01.md`, `docs/reports/checklist_uji_smartphone_apk_2026-04-01.md`) | ✅ Selesai | Menambahkan mode metrik lokal anti-rate-limit, mengeksekusi evaluasi penuh tanpa blocker token eksternal, membangun APK release, dan menyiapkan checklist uji smartphone langsung |
| v1.20 | Cleanup artefak usang + konsolidasi dokumentasi perubahan + penguatan ringan pra-sidang (`apps/evaluation/results/*`, `docs/reports/ringkasan_sidang_terkonsolidasi.md`, `docs/governance/change_ledger.md`, `apps/evaluation/generate_sidang_summary.py`, `apps/backend/app/services/llm_service.py`) | ✅ Selesai | Menyisakan 2 hasil uji terbaru, merampingkan report/log perubahan menjadi dokumen inti, menambah logging fallback terstruktur, dan menyiapkan ringkasan sidang otomatis |

### 6.5 Checklist Pra-Sidang Skripsi

**🔴 Perbaikan Retrieval (WAJIB sebelum evaluasi DeepEval):**
- [ ] **Phase 1**: Ubah `document_builder.py` — identifier eksplisit + repetisi nama surah 3x (lihat `rag_retrieval_analysis.md` R1+R2)
- [ ] **Phase 1**: Hapus chunking tafsir tahlili → 1 dokumen per ayat (lihat `rag_retrieval_analysis.md` R7)
- [ ] **Phase 1**: Rebuild Qdrant collection (`python chunking.py` ulang dari awal)
- [ ] **Phase 1**: Tambahkan threshold adaptif di `rag_service.py` (0.60 untuk query surah, 0.80 tematik)
- [ ] **Phase 1**: Jalankan `test_retrieval_quality.py` — semua 10 test case harus lulus
- [ ] **Phase 2**: Implementasikan `detect_surah_from_query()` + filter Qdrant di `embedding_service.py`
- [ ] **Phase 2**: Bangun `SURAH_NAME_MAP` lengkap 114 surah + variasi penulisan

**Implementasi Teknis Lainnya:**
- [x] Log penggunaan fallback LLM yang terstruktur (catat kapan fallback aktif)
- [ ] Idempotency check di `ingestion.py` (hindari duplikasi vektor Qdrant)
- [ ] GitHub Actions minimal untuk auto-test backend saat push
- [ ] Export Postman Collection dari Swagger → sertakan di lampiran
- [ ] Update `ApiConfig._productionUrl` dengan URL server aktual sebelum demo/sidang
- [ ] Set `ApiConfig.isProduction = true` untuk build produksi

**Dokumentasi Laporan:**
- [ ] Bab III: Sub-bab "Perubahan dari Proposal" (OpenAI → Gemini, justifikasi)
- [ ] Bab III: Sub-bab "Perbaikan Strategi Embedding" — dokumentasikan perubahan `document_builder.py` dan alasannya
- [ ] Bab III: Ablation study threshold (0.70/0.75/0.80/0.85) sebagai justifikasi empiris
- [ ] Bab III: Diagram lengkap grounded generation & negative rejection
- [ ] Bab III: Diagram mekanisme penyimpanan data Firestore
- [ ] Bab III: Tabel prinsip-prinsip software yang diterapkan
- [ ] Bab III: State diagram deployment
- [ ] Bab IV: Justifikasi cosine similarity dengan referensi Yahadi et al.

**Pengujian:**
- [ ] Rekrut minimal 2–3 pakar Al-Qur'an dari latar belakang berbeda untuk UAT teologis
- [ ] Buat dan jalankan kuesioner UAT pakar terstruktur
- [ ] Jalankan ablation study threshold similarity
- [ ] Jalankan `run_evaluation.py` dengan DeepEval + BERTScore (SETELAH retrieval diperbaiki)
- [ ] Kumpulkan minimal 100 responden untuk black-box testing & UAT mahasiswa

### 6.6 Dokumen Terkait

| Dokumen | Deskripsi |
|---------|-----------|
| `claude.MD` (dokumen ini) | BRD + PRD + TRD sistem lengkap |
| `rag_retrieval_analysis.md` | Analisis mendalam + kode perbaikan untuk Issue #9 (retrieval failure nama surah) |

---

<a name="sinkronisasi"></a>
# BAGIAN 7 — Sinkronisasi Dokumen Terbaru & Rekomendasi

### 7.1 Status Sinkronisasi Dokumen (Per 2026-04-06)

Dokumen operasional terbaru telah diselaraskan dengan landasan BRD/PRD/TRD di dokumen ini:

| Dokumen | Status | Catatan Sinkronisasi |
|---------|--------|----------------------|
| `docs/roadmaps/implementation_master_playbook_2026-03-30.md` | ✅ Sinkron | Menetapkan guardrail wajib: grounding, score gate, negative rejection, fallback chain, auth + rate limit |
| `docs/roadmaps/next_phase_roadmap_100_percent_2026-03-30.md` | ✅ Sinkron | Menurunkan checklist pra-sidang menjadi action plan eksekusi + quality gate sebelum build APK |
| `docs/roadmaps/efficiency_master_roadmap_2026-04-01.md` | ✅ Sinkron | Menjadi roadmap efisiensi utama (S1-safe) untuk retrieval, evaluasi, dan quality gate |
| `docs/roadmaps/rencana_optimasi_efisiensi_konsistensi_bahasa_2026-04-01.md` | ✅ Sinkron | Menjadi rencana eksekusi bertahap untuk optimasi, efisiensi, dan konsistensi bahasa/penamaan Indonesia |
| `docs/roadmaps/rencana_analisis_review_debugging_optimasi_bertahap_folder_2026-04-01.md` | ✅ Sinkron | Menjadi rencana bertahap analisis dan problem solving folder demi folder mulai dari isi paling sedikit |
| `docs/governance/commenting-guidelines.md` | ✅ Sinkron | Menambahkan standar komentar risiko domain untuk komponen retrieval/rejection/fallback/auth |
| `docs/governance/standar-bahasa-penamaan-indonesia.md` | ✅ Sinkron | Menjadi standar wajib normalisasi bahasa Indonesia dan aturan pengecualian istilah teknis |
| `docs/governance/change_ledger.md` | ✅ Sinkron | Ledger terkonsolidasi (ringkas) untuk audit perubahan aktif |
| `docs/reports/ringkasan_sidang_terkonsolidasi.md` | ✅ Sinkron | Ringkasan metrik evaluasi terbaru siap presentasi sidang |
| `docs/reports/checklist_uji_smartphone_apk_2026-04-01.md` | ✅ Sinkron | Checklist uji perangkat nyata (auth multi-akun, memory/context, session, stabilitas jaringan, dan acceptance) |
| `docs/reports/QuranRAG.postman_collection.json` | ✅ Sinkron | Lampiran Postman collection untuk dokumentasi endpoint dan kebutuhan sidang |

### 7.2 Tambahan / Perbaikan / Revisi yang Direkomendasikan

1. **Konsistensi status dokumen**
  - Jangan lagi menandai dokumen ini sebagai "FINAL" sebelum seluruh checklist 6.5 benar-benar selesai.
  - Gunakan pola versi inkremental (`v1.x`) setiap ada perubahan kebijakan, metrik, atau arsitektur.

2. **Kebijakan closure berbasis bukti**
  - Setiap status "selesai" harus menyertakan artefak bukti: log test retrieval, CSV evaluasi, dan output ablation.
  - Jika artefak belum tersedia, status harus tetap "open" walau implementasi kode sudah masuk.

3. **Penguatan kesiapan sidang**
  - Tambahkan Postman collection hasil export OpenAPI sebagai lampiran wajib.
  - Jalankan UAT pakar lintas latar (minimal 2–3 pakar) dengan instrumen penilaian terstruktur.

4. **Penguatan readiness produksi/demo**
  - Finalisasi `ApiConfig._productionUrl` dan set `isProduction = true` hanya saat build rilis.
  - Tambahkan CI minimum (backend test) untuk menekan risiko regresi menjelang sidang.

### 7.3 Catatan Operasional Lanjutan

- `claude.MD` tetap menjadi acuan akademik dan arsitektural utama.
- Dokumen roadmap diposisikan sebagai turunan eksekusi (bukan pengganti landasan).
- Jika ada konflik isi antar dokumen, keputusan akhir mengikuti dokumen ini lalu disinkronkan ke dokumen turunannya.

### 7.4 Delta Verifikasi Cepat (Berbasis Isi Repo, 2026-04-06)

Hasil audit ringan tanpa menjalankan evaluasi berat:

- **Terkonfirmasi selesai:** fallback chain LLM (`primary -> fallback -> FALLBACK_MESSAGE`) sudah terimplementasi di backend.
- **Terkonfirmasi selesai:** status frontend (`flutter analyze` bersih, `flutter test` lulus) tetap tercatat sebagai gate yang sudah lewat.
- **Terkonfirmasi selesai:** workflow CI minimal backend tersedia di `.github/workflows/backend-tests.yml`.
- **Terkonfirmasi selesai:** Postman collection tersedia di `docs/reports/QuranRAG.postman_collection.json`.
- **Terkonfirmasi selesai:** `ApiConfig` production sudah difinalkan (`API_BASE_URL` + `PRODUCTION_MODE` via `--dart-define`) dan build release berhasil.
- **Terkonfirmasi selesai:** idempotency check eksplisit untuk `ingestion.py` sudah ditambahkan (dedup key `surah-ayat` + opsi `--force-refresh`).
- **Terkonfirmasi selesai:** backend tier-1 tests lulus (`51 passed`) dan APK release berhasil dibuat di `apps/frontend/build/app/outputs/flutter-apk/app-release.apk`.
- **Terkonfirmasi selesai:** gate retrieval final sudah diverifikasi (`test_retrieval_quality.py` lulus `10/10`) dengan artefak log `apps/evaluation/results/retrieval_quality_20260331_183458.log`.
- **Terkonfirmasi selesai:** eksekusi ulang evaluasi resmi terbaru telah dijalankan dengan fallback evaluator model open-source Groq (`llama-3.1-8b-instant` → `llama-3.3-70b-versatile`) dan artefak `hasil_evaluasi_20260331_202227.csv`, `deepeval_detail_20260331_202227.csv`, `bertscore_detail_20260331_202227.csv`, dan `ringkasan_metrik_20260331_202227.csv`.
- **Terkonfirmasi selesai:** patch `off-domain early rejection` di `rag_service.py` + unit test `test_rag_service.py` lulus (`8 passed`).
- **Terkonfirmasi selesai:** eksekusi ulang cepat pasca-patch (`--skip-deepeval --skip-bertscore`) menghasilkan Negative Rejection Rate `100%` dengan artefak `hasil_evaluasi_20260331_204043.csv` dan `ringkasan_metrik_20260331_204043.csv`.
- **Terkonfirmasi selesai:** optimasi pasca-patch pada layer generasi (`llm_service.py` prompt simplification) dan layer retrieval-context (`rag_service.py` bounded context + history clipping) sudah diterapkan.
- **Terkonfirmasi selesai:** uji cepat terbaru tanpa metrik berat pada backend lokal (`AUTH_ENABLED=false`, port 8001) menghasilkan `7/7` kasus positif terjawab, `3/3` kasus negatif ditolak, `0` error, Negative Rejection Rate `100%`, rata-rata respons `11.90 detik`; artefak `hasil_evaluasi_20260331_222252.csv` dan `ringkasan_metrik_20260331_222252.csv`.
- **Terkonfirmasi selesai:** uji cepat terhadap backend Docker auth aktif terdokumentasi sebagai bukti kontrol akses (`401` tanpa token) dengan artefak `hasil_evaluasi_20260331_221747.csv` dan `ringkasan_metrik_20260331_221747.csv`.
- **Terkonfirmasi selesai:** skrip evaluasi A/B endpoint-level tersedia di `apps/evaluation/run_ab_evaluation.py` dan sudah tervalidasi (CLI help + uji cepat auth-on), dengan artefak `apps/evaluation/results/ab_summary_20260331_224157.csv`.
- **Terkonfirmasi selesai:** eksekusi nyata A/B auth-off (`baseline_long_context` vs `candidate_compact`) berhasil dijalankan end-to-end; keduanya `Success Rate=100%`, `Negative Rejection=100%`, dan varian compact menang latensi (`16.8270s` vs `22.5760s`) dengan artefak `apps/evaluation/results/ab_summary_20260331_233012.csv`.
- **Terkonfirmasi selesai:** eksekusi ulang A/B operasional terbaru (`--skip-deepeval`, BERTScore aktif) mengonfirmasi varian compact tetap unggul pada `BERTScore F1` (`0.6613` vs `0.6554`) dan latensi (`13.5950s` vs `20.9000s`) dengan artefak `apps/evaluation/results/ab_summary_20260401_114843.csv`.
- **Terkonfirmasi selesai:** kontrol throttling/subset untuk A/B evaluator telah diaktifkan (`--max-cases`, `--max-positive-deepeval`, `--query-delay-seconds`, `--deepeval-delay-seconds`) dan uji pembuktian berhasil dieksekusi end-to-end; varian kandidat tetap unggul pada `BERTScore F1` (`0.6688` vs `0.6540`) dan latensi (`9.6675s` vs `26.6900s`) dengan artefak `apps/evaluation/results/ab_summary_20260401_123149.csv`.
- **Terkonfirmasi selesai:** eksekusi ulang A/B operasional terbaru pasca-throttling pembuktian (`--skip-deepeval`, `--query-delay-seconds=0.5`) mengonfirmasi varian kandidat tetap unggul pada `BERTScore F1` (`0.6656` vs `0.6537`) dan latensi (`13.2160s` vs `20.4900s`) dengan `Negative Rejection` tetap `100%` pada kedua varian; artefak `apps/evaluation/results/ab_summary_20260401_124148.csv`.
- **Masih open (evaluator DeepEval):** DeepEval eksekusi penuh masih belum stabil karena `rate_limit_exceeded` dan `json_validate_failed` pada evaluator model tertentu; mitigasi sementara memakai eksekusi ulang A/B dengan `--skip-deepeval` untuk keputusan operasional cepat.
- **Terkonfirmasi selesai (eksekusi):** eksekusi penuh A/B terbaru (`DeepEval + BERTScore`) menghasilkan artefak lengkap `apps/evaluation/results/ab_summary_20260401_121358.csv`, namun DeepEval tetap tidak reliabel (skor nol akibat limit TPD evaluator), sementara metrik operasional tetap kuat (`Success Rate=100%`, `Negative Rejection=100%`) dan varian kandidat unggul latensi (`10.2500s` vs `20.3650s`).
- **Masih open (kualitas):** DeepEval kini parsial namun belum lolos gate (`Faithfulness=0.0`, `Answer Relevancy=0.5`, banyak baris `N/A` akibat `tool_use_failed`/rate-limit), BERTScore F1 `0.6372`. Catatan: metrik rejection sudah membaik menjadi `100%` pada eksekusi ulang cepat pasca-patch.
- **Masih open (UAT pakar):** APK release tersedia, tetapi validasi pakar ditahan sampai gate evaluasi otomatis memenuhi kebijakan >= `80%` pada metrik utama.
- **Terkonfirmasi selesai:** cleanup artefak hasil uji dilakukan dengan menyisakan 2 file terbaru di `apps/evaluation/results/` untuk mengurangi noise repository.
- **Terkonfirmasi selesai:** dokumen progres/perubahan yang tersebar sudah dikonsolidasikan menjadi dokumen inti `docs/governance/change_ledger.md` dan `docs/reports/ringkasan_sidang_terkonsolidasi.md`.
- **Terkonfirmasi selesai:** logging fallback LLM kini terstruktur (`LLM_FAIL`, `LLM_FALLBACK_TRIGGER`, `LLM_STREAM_FAIL`) untuk memudahkan penjelasan insiden saat demo.
- **Terkonfirmasi selesai:** generator ringkasan sidang otomatis tersedia di `apps/evaluation/generate_sidang_summary.py`.

Catatan konsistensi target metrik:
- **Baseline penelitian** tetap mengacu ke target minimum pada bagian evaluasi (mis. Faithfulness/Relevancy >= 0.70, BERTScore F1 >= 0.50, Negative Rejection 100%).
- **Gate operasional pra-validasi pakar** saat ini menggunakan ambang lebih ketat `>=80%` untuk metrik utama sebagai quality gate sementara.
- Jika terjadi perbedaan wording antar dokumen, keputusan operasional mengikuti gate `>=80%`, sementara pelaporan akademik tetap menyebut baseline penelitian.

### 7.5 Rencana Matang & Implementasi Rekomendasi Ringan (S1-Friendly)

Rencana ini difokuskan pada langkah berisiko rendah namun berdampak tinggi untuk kesiapan sidang:

1. **Rapikan artefak agar reviewer fokus pada bukti terbaru**
  - Implementasi: selesai (`apps/evaluation/results` disisakan 2 file terbaru).
2. **Konsolidasikan dokumentasi perubahan agar mudah dipahami penguji**
  - Implementasi: selesai (`change_ledger` terkonsolidasi + ringkasan sidang terpadu).
3. **Perkuat observability fallback LLM tanpa menambah kompleksitas arsitektur**
  - Implementasi: selesai (structured fallback logging pada `llm_service.py`).
4. **Sediakan ringkasan metrik siap presentasi satu perintah**
  - Implementasi: selesai (`apps/evaluation/generate_sidang_summary.py`).

Status implementasi rekomendasi ringan: **100% selesai**.

### 7.6 Kebijakan Wajib Batas Panjang File (Clean Architecture)

Mulai dokumen ini diperbarui, proyek menerapkan kebijakan wajib untuk menjaga kode tetap modular, bersih, dan mudah dirawat.

#### 7.5.1 Aturan Batas Panjang File

1. **File Backend / Logic Umum**
  - Maksimum: **300 baris** per file.
  - Jika melebihi 300 baris, file **wajib direfaktor**.

2. **File Backend AI / LLM**
  - Berlaku untuk file yang memuat: pemanggilan LLM, prompt engineering, pipeline AI, integrasi model, logika RAG, embedding, atau orkestrasi agent.
  - Maksimum: **500 baris** per file.
  - Jika melebihi 500 baris, file **wajib direfaktor**.

3. **File Frontend**
  - Berlaku untuk: `.jsx`, `.tsx`, `.vue`, `.svelte`, `.html`, `.css`, `.scss`, serta file komponen/halaman UI.
  - **Tidak ada batas panjang baris yang dipaksakan** (refaktor berdasarkan panjang file dilewati untuk kategori ini).

#### 7.5.2 Instruksi Deteksi (Wajib sebelum Refaktor)

- Pindai seluruh file dalam proyek.
- Hitung total baris per file (gunakan hitungan baris mentah untuk keamanan).
- Klasifikasikan tipe file: `Backend Umum` | `Backend AI/LLM` | `Frontend`.
- Tandai semua file yang melampaui batas kategori masing-masing.
- Laporkan daftar file yang ditandai **sebelum** refaktor dilakukan.

#### 7.5.3 Instruksi Refaktor (Wajib dipatuhi)

1. Analisis tanggung jawab dalam file (fungsi, kelas, kelompok logika).
2. Pecah berdasarkan **Single Responsibility Principle (SRP)**.
3. Gunakan nama file baru yang deskriptif dan jelas.
4. Pertahankan seluruh logika bisnis, signature fungsi, dan perilaku yang ada (hanya restrukturisasi).
5. Perbarui seluruh import/export yang terdampak.
6. Pastikan tidak ada circular dependency.
7. Jika file dipecah menjadi folder modul, tambahkan `__init__.py` untuk re-export yang rapi.

#### 7.5.4 Batasan Implementasi

- Dilarang refaktor file frontend karena alasan batas panjang file.
- Dilarang mengubah perilaku/logika; hanya merestrukturisasi.
- Dilarang menggabungkan file; hanya pemecahan file.
- Dilarang meninggalkan fungsi tanpa tempat modul yang jelas.
- Setelah refaktor, wajib verifikasi dengan test yang relevan.

#### 7.5.5 Pengecualian Artefak Non-Source (Wajib Dipahami)

Aturan batas panjang file pada bagian ini **berfokus pada file source code executable**. Oleh karena itu, item berikut dikecualikan dari kewajiban split file:

- **Dataset mentah / artefak data besar** (contoh: file JSON korpus ayat hasil ingestion).
- **Dokumen landasan akademik / laporan riset** (contoh: BRD/PRD/TRD, analisis eksperimen panjang).
- **Dokumen lampiran bukti** yang memang bersifat naratif panjang.

Ketentuan wajib untuk file yang dikecualikan:

1. Tetap dicatat pada audit dengan status **excluded** (bukan ignored diam-diam).
2. Wajib memiliki alasan pengecualian yang eksplisit pada laporan audit.
3. Tidak boleh berisi logika executable inti aplikasi.

### 7.7 Kebijakan Wajib Change Ledger (Audit Perubahan)

Mulai dokumen ini diperbarui, setiap perubahan proyek **wajib** dicatat pada ledger perubahan agar jejak eksekusi dapat diaudit saat sidang/validasi.

#### 7.6.1 Ruang Lingkup yang Wajib Dicatat

Seluruh aktivitas berikut wajib tercatat (tanpa pengecualian):

1. **Edit** file (perubahan isi).
2. **Tambah** file/fungsi/modul baru.
3. **Hapus** file/fungsi/modul.
4. **Kurang/Reduce** (pemangkasan prompt, konteks, parameter, dependensi).
5. **Saran/Rekomendasi** teknis yang memengaruhi roadmap atau quality gate.
6. **Perbaikan/Fix** bug, regression, atau hardening.

#### 7.6.2 Lokasi Ledger dan Format Minimal

- Ledger utama: `docs/governance/change_ledger.md`.
- Format entri minimal harus memuat:
  - `Tanggal/Waktu`
  - `Jenis` (`ADD | EDIT | DELETE | REDUCE | RECOMMENDATION | FIX`)
  - `File Terdampak`
  - `Ringkasan Perubahan`
  - `Alasan/WHY`
  - `Validasi` (test/command/check yang dijalankan)
  - `Artefak Bukti` (log/CSV/path output)

#### 7.6.3 Aturan Operasional

1. Setiap task teknis selesai **wajib** diikuti update ledger pada hari yang sama.
2. Klaim status "selesai" tanpa entri ledger dianggap **belum valid**.
3. Jika perubahan hanya berupa rekomendasi (tanpa edit kode), entri tetap wajib dibuat dengan jenis `RECOMMENDATION`.
4. Jika perubahan dibatalkan/rollback, harus dicatat sebagai entri baru (jangan menghapus histori).

---

*Dokumen ini v1.20 (**dokumen hidup**) — berfungsi sebagai landasan utama BRD/PRD/TRD dan rujukan sinkronisasi untuk dokumen operasional. Lihat `rag_retrieval_analysis.md` untuk panduan teknis perbaikan retrieval.*


