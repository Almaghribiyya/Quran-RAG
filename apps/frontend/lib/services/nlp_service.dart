import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:firebase_auth/firebase_auth.dart';
import 'package:http/http.dart' as http;

import '../config/api_config.dart';

// WHY: ViewModel butuh tipe error domain agar bisa mapping UI state
// (snackbar, re-login prompt, retry hint) tanpa parsing string mentah.
class NlpException implements Exception {
  final String message;
  final int? statusCode;
  const NlpException(this.message, {this.statusCode});

  @override
  String toString() => message;
}

// WHY: Dipakai saat user menekan tombol Stop; ini bukan error server.
class NlpCancelledException implements Exception {
  const NlpCancelledException();
}

// WHY: NlpService jadi boundary tunggal komunikasi ke backend RAG.
// Semua kebijakan I/O (auth header, retry, timeout, status mapping)
// dipusatkan di sini agar ViewModel tetap fokus pada state UI.
class NlpService {
  final String baseUrl;
  final Future<String?> Function()? _authTokenProvider;

  NlpService({String? baseUrl, Future<String?> Function()? authTokenProvider})
    : baseUrl = baseUrl ?? ApiConfig.baseUrl,
      _authTokenProvider = authTokenProvider;

  // WHY: Injection `authTokenProvider` menjaga testability tanpa Firebase nyata.
  // Ref: docs/commenting-guidelines.md (hindari hard dependency di test unit).
  Future<String?> _getAuthToken() async {
    final authTokenProvider = _authTokenProvider;
    if (authTokenProvider != null) return authTokenProvider();
    final user = FirebaseAuth.instance.currentUser;
    if (user == null) return null;
    return await user.getIdToken(true);
  }

  // WHY: Endpoint sinkron dipakai sebagai baseline stabil sebelum SSE.
  // WARNING: `client` yang di-pass dari luar tidak ditutup di sini karena
  // lifecycle dimiliki pemanggil (dipakai untuk fitur Stop Response).
  Future<Map<String, dynamic>> getAnswerFromVectorDB(
    String query, {
    int topK = 3,
    http.Client? client,
    List<Map<String, String>>? chatHistory,
  }) async {
    final url = Uri.parse('$baseUrl/api/ask');
    final effectiveClient = client ?? http.Client();
    final shouldCloseClient = client == null;

    // WHY: Token bersifat opsional saat AUTH backend dimatikan (dev mode).
    final headers = <String, String>{'Content-Type': 'application/json'};
    final token = await _getAuthToken();
    if (token != null) {
      headers['Authorization'] = 'Bearer $token';
    }

    final bodyMap = <String, dynamic>{'pertanyaan': query, 'top_k': topK};

    // WHY: Kirim riwayat hanya saat ada isi agar payload tetap ramping.
    if (chatHistory != null && chatHistory.isNotEmpty) {
      bodyMap['riwayat_percakapan'] = chatHistory
          .map((m) => {
                'peran': (m['peran'] ?? 'user').toString().toLowerCase(),
                'konten': (m['konten'] ?? '').toString()
              })
          .toList();
    }

    final body = json.encode(bodyMap);

    // WHY: Retry hanya menutupi error transport sementara, bukan 4xx/5xx.
    http.Response? response;
    Exception? lastError;

    try {
      for (int attempt = 0; attempt <= ApiConfig.maxRetries; attempt++) {
        try {
          response = await effectiveClient
              .post(url, headers: headers, body: body)
              .timeout(Duration(seconds: ApiConfig.timeoutSeconds));
          break;
        } on http.ClientException catch (e) {
          final errorMessage = e.message.toLowerCase();
          if (errorMessage.contains('client is closed')) {
            throw const NlpCancelledException();
          }

          lastError = NlpException(
            'Tidak dapat terhubung ke server. '
            'Periksa koneksi internet Anda.',
          );
        } on TimeoutException {
          lastError = const NlpException(
            'Server membutuhkan waktu terlalu lama untuk merespons. '
            'Silakan coba lagi.',
          );
        } on SocketException {
          lastError = const NlpException(
            'Tidak dapat terhubung ke server. '
            'Periksa koneksi internet Anda.',
          );
        } catch (e) {
          if (e is NlpCancelledException) rethrow;
          lastError = NlpException('Terjadi kesalahan jaringan: $e');
        }

        // WHY: Backoff statis sederhana; cukup untuk skala TA saat ini.
        // TODO: Pertimbangkan exponential backoff + jitter untuk produksi.
        if (attempt < ApiConfig.maxRetries) {
          await Future.delayed(Duration(milliseconds: ApiConfig.retryDelayMs));
        }
      }

      // WHY: Seluruh percobaan gagal di level jaringan/timeout.
      if (response == null) {
        throw lastError ?? const NlpException('Gagal menghubungi server.');
      }

      // WHY: Mapping status code -> pesan user-friendly dipusatkan di service
      // agar konsisten lintas layar dan mudah diuji unit test.
      switch (response.statusCode) {
        case 200:
          final data = json.decode(response.body);
          return {
            'answer': data['jawaban_llm'] ?? '',
            'references': data['referensi'] ?? [],
            'skor_tertinggi': data['skor_tertinggi'] ?? 0.0,
          };
        case 401:
          String message = 'Sesi login telah berakhir. Silakan login ulang.';
          try {
            final body = json.decode(response.body);
            final detail = (body['detail'] ?? '').toString().trim();
            if (detail.isNotEmpty) {
              message = detail;
            }
          } catch (_) {}
          throw NlpException(
            message,
            statusCode: 401,
          );
        case 429:
          throw const NlpException(
            'Terlalu banyak pertanyaan. Tunggu sebentar lalu coba lagi.',
            statusCode: 429,
          );
        case 422:
          throw const NlpException(
            'Pertanyaan tidak valid. Pastikan pertanyaan minimal 3 karakter.',
            statusCode: 422,
          );
        default:
          throw NlpException(
            'Server mengalami gangguan (${response.statusCode}). '
            'Silakan coba lagi nanti.',
            statusCode: response.statusCode,
          );
      }
    } finally {
      // WHY: Jangan tutup client eksternal agar pembatalan tetap terkontrol.
      if (shouldCloseClient) effectiveClient.close();
    }
  }
}
