// WHY: Satu sumber konfigurasi endpoint backend untuk seluruh aplikasi.
// WARNING: Pastikan build release memakai URL backend yang benar.
library;

abstract final class ApiConfig {
  /// Alamat server backend.
  /// Diatur saat build melalui --dart-define=API_BASE_URL.
  static const String _definedBaseUrl = String.fromEnvironment(
    'API_BASE_URL',
    defaultValue: '',
  );

  // Fallback netral non-IP agar tidak terkunci ke jaringan lokal tertentu.
  static const String _fallbackBaseUrl = 'http://localhost:8000';

  /// Shortcut URL utama
  static String get baseUrl {
    final value = _definedBaseUrl.trim();
    final selected = value.isNotEmpty ? value : _fallbackBaseUrl;
    return selected.endsWith('/') ? selected.substring(0, selected.length - 1) : selected;
  }

  /// Timeout 60 detik menyesuaikan latensi LLM.
  static const int timeoutSeconds = 60;

  /// Guard sesi lintas frontend/backend.
  static const int sessionCharBudget = 36000;
  static const int sessionTokenBudget = 9000;

  /// Konfigurasi Retry & Delay (TA-Safe)
  static const int maxRetries = 2;
  static const int retryDelayMs = 1500;

  static String get askStreamEndpoint => '$baseUrl/api/ask/stream';
  static String get healthEndpoint => '$baseUrl/health';
}
