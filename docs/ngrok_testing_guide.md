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

### 5. Tutup tunnel setelah selesai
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

Cek status tunnel aktif:
$t = Invoke-RestMethod -Uri http://127.0.0.1:4040/api/tunnels; $t.tunnels | Select-Object -ExpandProperty public_url
