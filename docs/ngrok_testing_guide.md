# Panduan Ngrok untuk Testing Pakar dan Pengguna Jarak Jauh

Dokumen ini menjelaskan alur penggunaan ngrok pada proyek Sistem Tanya Jawab Al-Qur'an berbasis RAG ketika pengujian dilakukan via Zoom dan aplikasi diuji langsung pada perangkat masing-masing tester.

## Tujuan
- Membuka backend FastAPI lokal agar dapat diakses dari internet sementara.
- Memungkinkan APK yang sudah terpasang di perangkat pakar/pengguna terhubung ke backend yang sama.
- Menjaga Firebase Auth tetap aktif selama pengujian.

## Prinsip Arsitektur
1. Yang diekspos ke internet hanya backend FastAPI.
2. Qdrant tetap lokal/private.
3. Backend tetap memakai auth Firebase.
4. URL backend pada APK harus diarahkan ke URL ngrok.
5. Sesi testing harus terdokumentasi.

## Prasyarat
- Docker Compose berjalan untuk backend dan Qdrant.
- Endpoint backend lokal aktif di port 8000.
- Akun ngrok tersedia.
- APK Flutter tersedia untuk diinstal pada perangkat tester.
- Firebase Auth aktif.

## Alur Eksekusi

### 1. Jalankan backend lokal
Backend pada docker compose sudah dipetakan ke port 8000.

### 2. Buka tunnel ngrok ke port 8000
Tunnel ngrok diarahkan ke backend lokal. Hasilnya berupa URL publik HTTPS.

### 3. Catat URL publik ngrok
Contoh URL free yang Anda temukan saat ini:
- https://sprinkled-dipping-yearbook.ngrok-free.dev

### 4. Build APK dengan URL publik sebagai backend
Gunakan `API_BASE_URL` saat build:

```powershell
flutter build apk --release --dart-define=API_BASE_URL=https://sprinkled-dipping-yearbook.ngrok-free.dev
```

Jika ingin debug langsung pada device lokal:

```powershell
flutter run --dart-define=API_BASE_URL=https://abcd1234.ngrok-free.app
```

### 5. Install APK pada perangkat pakar/pengguna
- Install APK ke perangkat masing-masing.
- Login Firebase.
- Pastikan request masuk ke backend melalui URL ngrok.

### 6. Lakukan pengujian via Zoom
- Host Zoom menyiapkan sesi.
- Pengguna mengoperasikan APK di perangkat masing-masing.
- Pertanyaan diarahkan ke aplikasi, lalu diteruskan ke backend melalui ngrok.

### 7. Tutup tunnel setelah selesai
Setelah sesi selesai, matikan ngrok untuk menutup akses publik.

## Catatan Penting
- Jangan expose Qdrant ke internet.
- Jangan mematikan Firebase Auth.
- Jika URL ngrok berubah, rebuild APK dengan `--dart-define` baru.
- Jika memakai reserved domain ngrok, URL lebih stabil untuk beberapa sesi.

### Domain free ngrok

Jika Anda memakai akun free, gunakan domain free yang muncul dari ngrok saat tunnel aktif.

Contoh:

```powershell
ngrok http 8000
```

Catatan:
- Domain free bisa berubah jika tunnel dibuat ulang.
- Jika backend berjalan di Docker Compose, tunnel tetap diarahkan ke port `8000` pada host.
- APK Android tetap memakai `API_BASE_URL=https://sprinkled-dipping-yearbook.ngrok-free.dev` selama tunnel aktif.

## Target Android APK

Untuk sesi uji pakar/pengguna di perangkat Android:
- Build APK dengan `--dart-define=API_BASE_URL=https://sprinkled-dipping-yearbook.ngrok-free.dev`. 

flutter build apk --release --dart-define=API_BASE_URL=https://sprinkled-dipping-yearbook.ngrok-free.dev

- Install APK ke perangkat Android.
- Login Firebase di perangkat.
- Pastikan tunnel ngrok aktif selama sesi berlangsung.
- Setelah sesi selesai, hentikan tunnel agar URL publik tertutup.
- Gunakan akun Firebase khusus testing bila diperlukan.

## Checklist Pra-Uji
- [ ] Backend lokal sehat.
- [ ] Tunnel ngrok aktif.
- [ ] URL ngrok dicatat.
- [ ] APK dibuild dengan `API_BASE_URL` yang benar.
- [ ] Login Firebase berhasil di perangkat tester.
- [ ] Endpoint `/health` dan `/api/ask/stream` terjangkau.
- [ ] Saat inspeksi manual SSE, payload referensi hanya memakai `skor_kemiripan` sebagai skor canonical.

## Checklist Pasca-Uji
- [ ] Tunnel dimatikan.
- [ ] Hasil test dicatat.
- [ ] Error atau perilaku aneh didokumentasikan.
- [ ] URL ngrok baru disiapkan jika akan ada sesi berikutnya.

## Ubah endpoint tanpa build ulang APK

Jika IP lokal berubah dan Anda tidak ingin build ulang:
1. Buka aplikasi di perangkat Android.
2. Masuk ke halaman `Profil`.
3. Pilih `Endpoint Backend`.
4. Ganti base URL backend sesuai IP/URL terbaru.
5. Simpan (aplikasi akan mengecek `/health`).

Catatan:
- Nilai endpoint disimpan lokal di perangkat.
- Tombol `Reset Default` mengembalikan endpoint ke nilai bawaan saat APK dibuild.

## Catatan Kontrak Respons SSE

Artefak testing manual seperti Postman sebaiknya mengikuti kontrak runtime terbaru:
- Endpoint aktif tunggal: `/api/ask/stream`
- Urutan event sukses: `referensi -> token -> complete`
- Item pada `referensi` memakai satu skor canonical: `skor_kemiripan`
- Field legacy `skor_rrf` dan `skor_dense_cosine` tidak lagi menjadi bagian payload runtime



Cek status tunnel aktif:
Stop-Process -Name ngrok -Force

Cek status tunnel aktif:
$t = Invoke-RestMethod -Uri http://127.0.0.1:4040/api/tunnels; $t.tunnels | Select-Object -ExpandProperty public_url
