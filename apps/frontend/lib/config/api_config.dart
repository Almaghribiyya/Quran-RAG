// WHY: Satu sumber konfigurasi endpoint agar perpindahan dev/staging/prod
// WARNING: Pastikan build release tidak memakai host lokal.
library;

abstract final class ApiConfig {
  /// Alamat server backend.
  /// Gunakan IP Lokal (192.168.x.x) untuk uji coba via LAN/Hotspot.
  /// Ganti ke URL Ngrok/Localtunnel untuk uji coba jarak jauh dengan pakar/dosen.
  static const String _baseUrl = 'http://192.168.0.101:8000';
  // static const String _baseUrl = 'http://192.168.183.191:8000';

  /// Shortcut URL utama
  static String get baseUrl => _baseUrl;

  /// Timeout 60 detik menyesuaikan latensi LLM.
  static const int timeoutSeconds = 60;

  /// Konfigurasi Retry & Delay (TA-Safe)
  static const int maxRetries = 2;
  static const int retryDelayMs = 1500;

  static String get askEndpoint => '$baseUrl/api/ask';
  static String get askStreamEndpoint => '$baseUrl/api/ask/stream';
  static String get healthEndpoint => '$baseUrl/health';
}
