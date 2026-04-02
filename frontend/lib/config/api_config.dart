// WHY: Satu sumber konfigurasi endpoint agar perpindahan dev/staging/prod
// tidak tersebar di banyak service.
// WARNING: Pastikan build release tidak memakai host lokal.
library;

import 'package:flutter/foundation.dart' show kIsWeb, kReleaseMode;

abstract final class ApiConfig {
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

  // WARNING: Wajib sesuaikan IP LAN host backend sebelum demo device fisik.
  static const String _mobileDevUrl = 'http://192.168.0.101:8000';

  // WHY: URL nyata backend saat ini (server host proyek) untuk mode produksi/demo.
  static const String _productionUrl = 'http://192.168.0.101:8000';

  // WHY: Mendukung override saat build tanpa mengubah source code.
  // Contoh: flutter build apk --release --dart-define=API_BASE_URL=https://api.domain.com
  static String get productionUrl {
    const fromEnv = String.fromEnvironment('API_BASE_URL', defaultValue: '');
    final trimmed = fromEnv.trim();
    return trimmed.isNotEmpty ? trimmed : _productionUrl;
  }

  // WHY: Validasi eksplisit agar build release tidak menggunakan URL kosong.
  static bool get hasValidProductionUrl => productionUrl.startsWith('http');

  // WHY: Web emulator tidak bisa akses host LAN yang sama dengan device native.
  static String get baseUrl {
    if (isProduction) {
      if (!hasValidProductionUrl) {
        throw StateError(
          'Production URL belum valid. Set API_BASE_URL via --dart-define '
          'atau ubah _productionUrl dari placeholder.',
        );
      }
      return productionUrl;
    }

    // WARNING: Build release seharusnya tidak mengarah ke dev URL.
    if (kReleaseMode && !isProduction) {
      throw StateError(
        'Build release terdeteksi saat isProduction=false. '
        'Set isProduction=true untuk rilis produksi.',
      );
    }
    return kIsWeb ? _webDevUrl : _mobileDevUrl;
  }

  // Endpoint utama query sinkron RAG.
  static String get askEndpoint => '$baseUrl/api/ask';

  // Endpoint health check backend.
  static String get healthEndpoint => '$baseUrl/health';
}
