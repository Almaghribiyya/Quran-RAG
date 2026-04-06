// WHY: Satu sumber konfigurasi endpoint agar perpindahan dev/staging/prod
// WARNING: Pastikan build release tidak memakai host lokal.
library;

import 'package:flutter/foundation.dart' show kIsWeb, kReleaseMode;

abstract final class ApiConfig {
  // WHY: Override universal (dev/release) agar tidak perlu edit source saat ganti jaringan.
  // Contoh: --dart-define=API_BASE_URL=http://192.168.43.120:8000
  static const String _baseUrlFromEnv =
      String.fromEnvironment('API_BASE_URL', defaultValue: '');

  // WHY: Mode produksi dapat diaktifkan saat build tanpa edit source code.
  // Contoh: flutter build apk --release --dart-define=PRODUCTION_MODE=true
  static const bool isProduction =
      bool.fromEnvironment('PRODUCTION_MODE', defaultValue: false);

  // WHY: Timeout 60s menyesuaikan latensi LLM cloud + retrieval.
  static const int timeoutSeconds = 60;

  // WHY: Retry kecil cukup untuk gangguan jaringan transien mobile.
  static const int maxRetries = 2;

  // TODO: Pertimbangkan exponential backoff + jitter untuk produksi.
  static const int retryDelayMs = 1500;

  // Endpoint dev untuk Flutter web.
  static const String _webDevUrl = 'http://localhost:8000';

  // IP LAN host backend 
  static const String _mobileDevUrl = 'http://192.168.0.101:8000';

  // WHY: URL produksi/demo fallback bila env belum diset.
  static const String _productionUrl = 'http://192.168.0.101:8000';

  // WHY: Mendukung override saat build tanpa mengubah source code.
  // Contoh: flutter build apk --release --dart-define=API_BASE_URL=https://api.domain.com
  static String get productionUrl {
    final trimmed = _baseUrlFromEnv.trim();
    return trimmed.isNotEmpty ? trimmed : _productionUrl;
  }

  // WHY: Validasi eksplisit agar build release tidak menggunakan URL kosong.
  static bool get hasValidProductionUrl => productionUrl.startsWith('http');

  // WHY: Web emulator tidak bisa akses host LAN yang sama dengan device native.
  static String get baseUrl {
    final envUrl = _baseUrlFromEnv.trim();
    if (envUrl.isNotEmpty) {
      return envUrl;
    }

    if (isProduction) {
      if (!hasValidProductionUrl) {
        return _productionUrl;
      }
      return productionUrl;
    }

    // WARNING: Jika release tanpa override env, app akan memakai dev URL fallback.
    // Pastikan API_BASE_URL diset saat distribusi ke pengguna.
    if (kReleaseMode && !isProduction) {
      return _mobileDevUrl;
    }
    return kIsWeb ? _webDevUrl : _mobileDevUrl;
  }

  // Endpoint utama query sinkron RAG.
  static String get askEndpoint => '$baseUrl/api/ask';

  // Endpoint health check backend.
  static String get healthEndpoint => '$baseUrl/health';
}
