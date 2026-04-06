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
flutter build apk --release --dart-define=PRODUCTION_MODE=true --dart-define=API_BASE_URL=http://192.168.0.101:8000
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
