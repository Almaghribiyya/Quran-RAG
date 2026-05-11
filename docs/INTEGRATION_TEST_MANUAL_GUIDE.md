# Panduan Uji Integrasi Manual Sederhana

Dokumen ini disusun untuk kebutuhan pengujian integrasi proyek sistem tanya jawab Al-Qur'an berbasis RAG dalam cakupan skripsi sarjana. Fokusnya sederhana: membuktikan bahwa frontend, backend, autentikasi, dan alur tanya jawab sudah saling terhubung dan berjalan.

## Tujuan

Pengujian ini bertujuan membuktikan bahwa:

- backend dapat dijalankan dengan normal
- frontend dapat dibuka
- autentikasi pengguna berhasil
- pertanyaan dari frontend dapat dikirim ke backend
- backend mengembalikan jawaban ke frontend
- pengguna dapat logout kembali

## Cakupan Uji

Alur yang diuji hanya 1 skenario utama:

1. Backend aktif
2. Frontend dibuka
3. Pengguna login
4. Pengguna mengirim 1 pertanyaan
5. Sistem menampilkan 1 jawaban
6. Pengguna logout

Ini sudah cukup sebagai bukti integrasi layanan untuk kebutuhan skripsi.

## Kebutuhan

Sebelum mulai, pastikan tersedia:

- Docker Desktop aktif
- Chrome tersedia
- Flutter SDK tersedia
- kredensial Firebase backend sudah tersedia
- koneksi internet aktif

## Artefak yang Disimpan

Simpan bukti berikut ke `docs/reports`:

- hasil health check backend
- metadata token pengujian
- hasil unit test frontend
- screenshot halaman welcome
- screenshot halaman chat setelah login
- screenshot hasil jawaban
- screenshot logout kembali ke welcome

## Langkah 1: Jalankan Backend

Jalankan dari root project:

```powershell
cd C:\Users\Almaghribiyya\Downloads\TA
```

Aktifkan mode test autentikasi backend:

```powershell
$env:BACKEND_AUTH_ENABLED="false"
```

Jalankan backend:

```powershell
docker compose up -d --force-recreate backend
```

## Langkah 2: Verifikasi Backend

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" |
  ConvertTo-Json -Depth 5 |
  Set-Content .\docs\reports\integration_health_manual_latest.json
```

Hasil minimal yang diharapkan:

```text
status  : ok
message : Semua layanan inti backend berjalan normal.
```

## Langkah 3: Generate Token Uji

```powershell
$tokenResp = Invoke-RestMethod `
  -Method POST `
  -Uri "http://127.0.0.1:8000/dev/token/custom" `
  -Headers @{"x-integration-test-token"="test-token"}
```

Simpan metadata token:

```powershell
[pscustomobject]@{
  uid = $tokenResp.uid
  expires_in = $tokenResp.expires_in
  generated_at = (Get-Date).ToString("s")
} | ConvertTo-Json -Depth 5 |
  Set-Content .\docs\reports\integration_token_meta_manual_latest.json
```

## Langkah 4: Jalankan Frontend Secara Manual

Masuk ke folder frontend:

```powershell
cd .\apps\frontend
```

Jalankan aplikasi web:

```powershell
flutter run -d chrome --dart-define=API_BASE_URL=http://127.0.0.1:8000
```

Jika aplikasi sudah terbuka di Chrome, lakukan langkah manual berikut:

1. Pastikan halaman welcome tampil.
2. Login menggunakan alur yang tersedia pada aplikasi.
3. Pastikan masuk ke halaman chat.
4. Masukkan 1 pertanyaan, misalnya `Apa hukum riba?`
5. Pastikan jawaban tampil.
6. Logout dan pastikan kembali ke halaman welcome.

## Langkah 5: Simpan Bukti Screenshot

Ambil screenshot berikut dan simpan ke `docs/reports`:

- `manual_welcome_screen.png`
- `manual_chat_screen_after_login.png`
- `manual_question_submission.png`
- `manual_answer_result.png`
- `manual_logout_result.png`

Nama file boleh disesuaikan, tetapi sebaiknya konsisten.

## Langkah 6: Simpan Hasil Unit Test Frontend

Jika belum tersimpan, jalankan:

```powershell
flutter test test/services/nlp_service_test.dart --no-test-assets -r expanded
```

```powershell
flutter test test/viewmodels/chat_viewmodel_test.dart --no-test-assets -r expanded
```

Hasilnya dapat direferensikan dari:

- `docs/reports/frontend_unit_test_results_2026-05-11.md`

## Langkah 7: Referensikan ke Folder Bab

Dokumen laporan hasil uji manual sudah disediakan di:

- `Bab/laporan_hasil_uji_integrasi_manual.md`

Anda cukup mengisi tanggal, hasil, dan nama file screenshot sesuai bukti yang Anda kumpulkan.

## Setelah Selesai

Kembalikan backend ke mode normal:

```powershell
cd C:\Users\Almaghribiyya\Downloads\TA
Remove-Item Env:BACKEND_AUTH_ENABLED -ErrorAction SilentlyContinue
docker compose up -d --force-recreate backend
```

## Catatan Penulisan Skripsi

Kalimat singkat yang bisa dipakai:

> Uji integrasi dilakukan secara manual dan terarah pada alur utama sistem, yaitu login, pengiriman pertanyaan, penerimaan jawaban, dan logout. Pengujian ini digunakan sebagai bukti bahwa frontend, backend, dan layanan autentikasi telah berjalan saling terintegrasi dengan baik.
