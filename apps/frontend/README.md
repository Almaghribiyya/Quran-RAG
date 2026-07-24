# Frontend

A new Flutter project.

## Getting Started

This project is a starting point for a Flutter application.

A few resources to get you started if this is your first Flutter project:

- [Learn Flutter](https://docs.flutter.dev/get-started/learn-flutter)
- [Write your first Flutter app](https://docs.flutter.dev/get-started/codelab)
- [Flutter learning resources](https://docs.flutter.dev/reference/learning-resources)

For help getting started with Flutter development, view the
[online documentation](https://docs.flutter.dev/), which offers tutorials,
samples, guidance on mobile development, and a full API reference.

## Android Release Keystore + Firebase SHA Registration

### 1) Generate final release keystore

Run from folder `apps/frontend/android`:

```powershell
keytool -genkeypair -v -keystore upload-keystore.jks -keyalg RSA -keysize 2048 -validity 10000 -alias upload
```

### 2) Create `key.properties`

Copy `key.properties.example` to `key.properties`, then isi nilai final:

```properties
storePassword=...
keyPassword=...
keyAlias=upload
storeFile=upload-keystore.jks
```

### 3) Verify SHA-1 dan SHA-256 dari release keystore

Masih dari `apps/frontend/android`:

```powershell
keytool -list -v -keystore upload-keystore.jks -alias upload
```

Catat nilai:
- SHA1
- SHA256

### 4) Register SHA ke Firebase

1. Buka Firebase Console → Project `qur-an-rag`
2. Project settings → General → Your apps → Android (`com.example.frontend`)
3. Tambahkan SHA-1 dan SHA-256 hasil release keystore
4. Download ulang `google-services.json`
5. Ganti file `apps/frontend/android/app/google-services.json`

### 5) Build release signed APK (tanpa hardcode URL)

Run dari folder `apps/frontend`:

```powershell
flutter build apk --release --dart-define=PRODUCTION_MODE=true --dart-define=API_BASE_URL=http://<IP-BACKEND-AKTIF>:8000
```

Jika `android/key.properties` tersedia, build release otomatis pakai release keystore.

### 6) Build/Run fleksibel untuk pindah Wi-Fi atau hotspot

Tidak perlu edit file source saat IP backend berubah. Cukup ganti nilai `API_BASE_URL` saat run/build:

```powershell
# contoh run debug
flutter run --dart-define=API_BASE_URL=http://192.168.43.120:8000

# contoh build release
flutter build apk --release --dart-define=PRODUCTION_MODE=true --dart-define=API_BASE_URL=http://192.168.43.120:8000
```

Catatan:
- `API_BASE_URL` sekarang diprioritaskan untuk semua mode (debug/release).
- Jika `API_BASE_URL` tidak diisi, aplikasi memakai fallback internal `ApiConfig`.

## Remote testing via ngrok untuk Zoom + APK di perangkat masing-masing

Gunakan alur ini jika pakar atau target pengguna diuji dari jarak jauh, tetapi masing-masing memakai APK yang sudah diinstal di perangkat mereka.

### Prasyarat
- Backend FastAPI berjalan lokal pada port `8000`.
- Qdrant dan backend berjalan normal dari `docker compose`.
- Akun ngrok siap dipakai.
- Firebase Auth tetap aktif.

### Langkah 1 — Jalankan backend lokal
Pastikan backend bisa diakses pada:
- `http://localhost:8000/health`

### Langkah 2 — Buka tunnel ngrok ke port backend
Buat tunnel HTTP ke port `8000`. Jika memakai reserved domain, URL publik akan tetap mengikuti domain yang sudah Anda reservasi.

### Langkah 3 — Salin URL publik ngrok
Contoh URL free saat ini:
- `https://sprinkled-dipping-yearbook.ngrok-free.dev`

Jika tunnel dibuat ulang, URL free bisa berubah.

### Langkah 4 — Build APK dengan URL ngrok
Gunakan URL ngrok sebagai `API_BASE_URL` saat build APK:

```powershell
flutter build apk --release --dart-define=API_BASE_URL=https://xxxxxx.ngrok-free.app
```

Jika ingin uji debug dari device yang sama:

```powershell
flutter run --dart-define=API_BASE_URL=https://xxxxxx.ngrok-free.app
```

### Langkah 5 — Install APK di perangkat pakar/pengguna
- Install APK hasil build ke perangkat masing-masing.
- Login Firebase di aplikasi.
- Pastikan backend menerima token valid.

### Jika memakai reserved domain
Perintah tunnel (free):

```powershell
ngrok http 8000
```

Build APK:

```powershell
flutter build apk --release --dart-define=API_BASE_URL=https://sprinkled-dipping-yearbook.ngrok-free.dev
```

### Langkah 6 — Lakukan pengujian via Zoom
- Anda menayangkan Zoom.
- Pakar/pengguna menjalankan APK di perangkat mereka.
- Semua request diarahkan ke backend via URL ngrok.

### Langkah 7 — Setelah sesi selesai
- Hentikan tunnel ngrok.
- Bila perlu, rebuild APK atau update `API_BASE_URL` untuk sesi berikutnya.

### Catatan penting
- Jangan expose Qdrant secara publik.
- Jangan nonaktifkan auth untuk testing jarak jauh.
- Jika pakai URL ngrok berbeda, rebuild APK dengan `--dart-define` yang baru.
- Jika memakai reserved domain ngrok, URL bisa dipertahankan lebih stabil.

## Ganti endpoint backend tanpa rebuild APK

APK sekarang mendukung override endpoint backend dari dalam aplikasi.

Langkah di aplikasi Android:
1. Buka halaman `Profil`.
2. Pilih menu `Endpoint Backend`.
3. Isi base URL backend baru (contoh `http://192.168.1.10:8000` atau `https://...ngrok-free.dev`).
4. Tekan `Simpan` (aplikasi akan validasi `/health`).

Jika ingin kembali ke endpoint bawaan build:
- Buka dialog yang sama, lalu tekan `Reset Default`.

Dengan ini, perubahan IP lokal/LAN tidak lagi mengharuskan build ulang APK setiap kali.
