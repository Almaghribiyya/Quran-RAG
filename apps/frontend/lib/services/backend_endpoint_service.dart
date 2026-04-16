import 'package:shared_preferences/shared_preferences.dart';

import '../config/api_config.dart';

class BackendEndpointService {
  static const String _overrideKey = 'backend_base_url_override';

  Future<String> getBaseUrl() async {
    final prefs = await SharedPreferences.getInstance();
    final stored = prefs.getString(_overrideKey);
    final normalized = _normalizeBaseUrl(stored);
    return normalized ?? ApiConfig.baseUrl;
  }

  Future<void> setBaseUrlOverride(String baseUrl) async {
    final normalized = _normalizeBaseUrl(baseUrl);
    if (normalized == null) {
      throw ArgumentError('Base URL backend tidak valid.');
    }

    final prefs = await SharedPreferences.getInstance();
    await prefs.setString(_overrideKey, normalized);
  }

  Future<void> clearBaseUrlOverride() async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.remove(_overrideKey);
  }

  String? _normalizeBaseUrl(String? rawBaseUrl) {
    final raw = rawBaseUrl?.trim() ?? '';
    if (raw.isEmpty) return null;

    final candidate = raw.startsWith('http://') || raw.startsWith('https://')
        ? raw
        : 'http://$raw';

    final uri = Uri.tryParse(candidate);
    if (uri == null || (uri.scheme != 'http' && uri.scheme != 'https')) {
      return null;
    }

    if (uri.host.isEmpty) return null;
    return uri.origin;
  }
}