// WHY: Satu sumber konfigurasi endpoint agar perpindahan dev/staging/prod
// WARNING: Pastikan build release tidak memakai host lokal.
library;

abstract final class ApiConfig {
  /// Alamat server backend.
  /// Gunakan IP Lokal (192.168.x.x) untuk uji coba via LAN/Hotspot.
  /// Ganti ke URL Ngrok/Localtunnel untuk uji coba jarak jauh dengan pakar/dosen.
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

  /// Konfigurasi Retry & Delay (TA-Safe)
  static const int maxRetries = 2;
  static const int retryDelayMs = 1500;

  static String get askStreamEndpoint => '$baseUrl/api/ask/stream';
  static String get healthEndpoint => '$baseUrl/health';
}
