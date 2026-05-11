# Panduan Integration Test Sederhana

Dokumen ini berisi langkah-langkah integration test yang ringan dan mudah dijalankan untuk proyek sistem tanya jawab Al-Qur'an berbasis RAG. Cakupan pengujian ini cukup untuk kebutuhan skripsi sarjana di Indonesia, yaitu sebagai bukti bahwa layanan utama saling terhubung dan berjalan dengan baik.

## Tujuan

Membuktikan bahwa komponen utama berikut saling terintegrasi:

- Backend FastAPI berjalan dengan normal
- Frontend Flutter dapat dibuka
- Login test dapat dilakukan dengan Firebase custom token
- Frontend dapat mengirim pertanyaan ke backend
- Backend mengembalikan jawaban ke frontend
- Logout kembali berhasil

## Cakupan Uji

Integration test ini sengaja dibuat sederhana. Hanya menguji satu alur utama:

1. Backend hidup
2. Generate custom token
3. Frontend login
4. Kirim 1 pertanyaan
5. Terima 1 jawaban
6. Logout

Ini sudah cukup sebagai bukti bahwa antar layanan utama berjalan satu sama lain.

## File yang Dipakai

- Test E2E frontend: [apps/frontend/integration_test/google_oauth_flow_e2e_test.dart](/abs/path/c:/Users/Almaghribiyya/Downloads/TA/apps/frontend/integration_test/google_oauth_flow_e2e_test.dart:1)
- Driver integration test: [apps/frontend/test_driver/integration_test.dart](/abs/path/c:/Users/Almaghribiyya/Downloads/TA/apps/frontend/test_driver/integration_test.dart:1)
- Konfigurasi Docker: [docker-compose.yml](/abs/path/c:/Users/Almaghribiyya/Downloads/TA/docker-compose.yml:1)

## Yang Dibutuhkan

Sebelum menjalankan test, pastikan hal-hal berikut tersedia:

- Flutter SDK sudah terpasang dan bisa dipanggil dari terminal
- Python backend dependency sudah terpasang atau backend bisa dijalankan via Docker
- Docker Desktop aktif jika memakai Docker Compose
- Firebase credentials backend tersedia
- Browser Chrome tersedia untuk target pengujian web

## Opsi yang Disarankan

Untuk skripsi, opsi paling sederhana adalah:

- Backend dijalankan dengan Docker Compose
- Frontend integration test dijalankan di Chrome
- Auth backend dimatikan sementara hanya untuk test custom token dengan override environment

## Langkah 1: Jalankan Qdrant dan Backend

Jalankan dari root project:

```powershell
cd C:\Users\Almaghribiyya\Downloads\TA
```

Aktifkan mode test backend:

```powershell
$env:BACKEND_AUTH_ENABLED="false"
```

Remove-Item Env:BACKEND_AUTH_ENABLED
docker compose up -d --force-recreate backend


Jalankan service:

```powershell
docker compose up -d qdrant backend
```

Jika container backend sebelumnya sudah pernah dibuat dengan mode lain, pakai recreate:

```powershell
docker compose up -d --force-recreate backend
```

## Langkah 2: Verifikasi Backend

Pastikan backend sehat:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"
```

Hasil minimal yang diharapkan:

```text
status  : ok
message : Semua layanan inti backend berjalan normal.
```

## Langkah 3: Generate Firebase Custom Token

Jalankan:

```powershell
$tokenResp = Invoke-RestMethod `
  -Method POST `
  -Uri "http://127.0.0.1:8000/dev/token/custom" `
  -Headers @{"x-integration-test-token"="test-token"}
```

Cek hasilnya:

```powershell
$tokenResp
```

Hasil minimal yang diharapkan:

```text
token      : eyJ...
uid        : integration-test-user
expires_in : 3600
```

## Langkah 4: Jalankan Integration Test Frontend

Masuk ke folder frontend:

```powershell
cd C:\Users\Almaghribiyya\Downloads\TA\apps\frontend
```

Jalankan integration test:

```powershell
flutter drive `
  --driver=test_driver/integration_test.dart `
  --target=integration_test/google_oauth_flow_e2e_test.dart `
  -d chrome `
  --dart-define=API_BASE_URL=http://127.0.0.1:8000 `
  --dart-define=FIREBASE_CUSTOM_TOKEN=$($tokenResp.token)
```

## Langkah 5: Simpan Hasil Pengujian

Kembali ke root project:

```powershell
cd C:\Users\Almaghribiyya\Downloads\TA
```

Buat folder laporan jika belum ada:

```powershell
New-Item -ItemType Directory -Force -Path .\docs\reports | Out-Null
```

Simpan hasil health check:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" |
  ConvertTo-Json -Depth 5 |
  Set-Content .\docs\reports\integration_health_latest.json
```

Simpan metadata token:

```powershell
[pscustomobject]@{
  uid = $tokenResp.uid
  expires_in = $tokenResp.expires_in
  generated_at = (Get-Date).ToString("s")
} | ConvertTo-Json -Depth 5 |
  Set-Content .\docs\reports\integration_token_meta_latest.json
```

Simpan log integration test langsung saat menjalankan test:

```powershell
cd .\apps\frontend

flutter drive `
  --driver=test_driver/integration_test.dart `
  --target=integration_test/google_oauth_flow_e2e_test.dart `
  -d chrome `
  --dart-define=API_BASE_URL=http://127.0.0.1:8000 `
  --dart-define=FIREBASE_CUSTOM_TOKEN=$($tokenResp.token) 2>&1 |
  Tee-Object ..\..\docs\reports\integration_google_oauth_latest.log
```

## Langkah 6: Buat Referensi ke Folder Bab

Jalankan dari root project:

```powershell
cd C:\Users\Almaghribiyya\Downloads\TA
```

Buat file referensi ringkas:

```powershell
@"
# Referensi Uji Integrasi

Tanggal: $(Get-Date -Format "yyyy-MM-dd HH:mm:ss")

Cakupan pengujian:
- Backend health check berhasil
- Generate custom token berhasil
- Frontend login dengan custom token berhasil
- Frontend berhasil mengirim pertanyaan ke backend
- Backend berhasil mengembalikan jawaban
- Logout berhasil

Artefak hasil:
- ../docs/reports/integration_health_latest.json
- ../docs/reports/integration_token_meta_latest.json
- ../docs/reports/integration_google_oauth_latest.log
"@ | Set-Content .\Bab\referensi_uji_integrasi_sederhana.md
```

## Hasil yang Diharapkan

Jika pengujian berhasil, maka:

- endpoint `/health` merespons normal
- endpoint `/dev/token/custom` menghasilkan token
- test Flutter berjalan sampai selesai tanpa error
- file hasil tersimpan di `docs/reports`
- file referensi tersimpan di folder `Bab`

## Ringkasan Command Paling Singkat

Jika ingin versi paling singkat:

```powershell
cd C:\Users\Almaghribiyya\Downloads\TA
$env:BACKEND_AUTH_ENABLED="false"
docker compose up -d --force-recreate backend
$tokenResp = Invoke-RestMethod -Method POST -Uri "http://127.0.0.1:8000/dev/token/custom" -Headers @{"x-integration-test-token"="test-token"}
cd .\apps\frontend
flutter drive --driver=test_driver/integration_test.dart --target=integration_test/google_oauth_flow_e2e_test.dart -d chrome --dart-define=API_BASE_URL=http://127.0.0.1:8000 --dart-define=FIREBASE_CUSTOM_TOKEN=$($tokenResp.token)
```

## Setelah Selesai

Kembalikan backend ke mode normal:

```powershell
Remove-Item Env:BACKEND_AUTH_ENABLED -ErrorAction SilentlyContinue
cd C:\Users\Almaghribiyya\Downloads\TA
docker compose up -d --force-recreate backend
```

## Catatan untuk Skripsi

Kalimat sederhana yang bisa dipakai dalam penulisan:

> Integration testing dilakukan secara sederhana pada alur login, pengiriman pertanyaan, penerimaan jawaban, dan logout. Pengujian ini digunakan sebagai bukti bahwa frontend, backend, dan layanan autentikasi telah berjalan terintegrasi dengan baik. Artefak hasil pengujian disimpan pada folder `docs/reports` dan direferensikan kembali pada folder `Bab`.
