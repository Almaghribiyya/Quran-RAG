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

  Never _throwForStatus(int statusCode, {String? responseBody}) {
    if (statusCode == 401) {
      String message = 'Sesi login telah berakhir. Silakan login ulang.';
      if (responseBody != null && responseBody.isNotEmpty) {
        try {
          final body = json.decode(responseBody);
          final detail = (body['detail'] ?? '').toString().trim();
          if (detail.isNotEmpty) {
            message = detail;
          }
        } catch (_) {}
      }
      throw NlpException(message, statusCode: 401);
    }

    if (statusCode == 429) {
      throw const NlpException(
        'Terlalu banyak pertanyaan. Tunggu sebentar lalu coba lagi.',
        statusCode: 429,
      );
    }

    if (statusCode == 422) {
      throw const NlpException(
        'Pertanyaan tidak valid. Pastikan pertanyaan minimal 3 karakter.',
        statusCode: 422,
      );
    }

    throw NlpException(
      'Server mengalami gangguan ($statusCode). Silakan coba lagi nanti.',
      statusCode: statusCode,
    );
  }

  Future<Map<String, dynamic>> _requestSync(
    String query, {
    required int topK,
    required http.Client effectiveClient,
    required Map<String, String> headers,
    List<Map<String, String>>? chatHistory,
  }) async {
    final url = Uri.parse(ApiConfig.askEndpoint);
    final bodyMap = <String, dynamic>{'pertanyaan': query, 'top_k': topK};

    if (chatHistory != null && chatHistory.isNotEmpty) {
      bodyMap['riwayat_percakapan'] = chatHistory
          .map((m) => {
                'peran': (m['peran'] ?? 'user').toString().toLowerCase(),
                'konten': (m['konten'] ?? '').toString(),
              })
          .toList();
    }

    final body = json.encode(bodyMap);
    http.Response? response;
    Exception? lastError;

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
        lastError = const NlpException(
          'Koneksi gagal. Periksa koneksi internet Anda.',
        );
      } on TimeoutException {
        lastError = const NlpException(
          'Server membutuhkan waktu terlalu lama untuk merespons. '
          'Silakan coba lagi.',
        );
      } on SocketException {
        lastError = const NlpException(
          'Koneksi gagal. Periksa koneksi internet Anda.',
        );
      } catch (e) {
        if (e is NlpCancelledException) rethrow;
        lastError = NlpException('Kesalahan jaringan: $e');
      }

      if (attempt < ApiConfig.maxRetries) {
        await Future.delayed(Duration(milliseconds: ApiConfig.retryDelayMs));
      }
    }

    if (response == null) {
      throw lastError ?? const NlpException('Gagal menghubungi server.');
    }

    if (response.statusCode != 200) {
      _throwForStatus(response.statusCode, responseBody: response.body);
    }

    final data = json.decode(response.body);
    return {
      'answer': data['jawaban_llm'] ?? '',
      'references': data['referensi'] ?? [],
      'skor_tertinggi': data['skor_tertinggi'] ?? 0.0,
    };
  }

  Future<Map<String, dynamic>> _requestStreamPrimary(
    String query, {
    required int topK,
    required http.Client effectiveClient,
    required Map<String, String> headers,
    List<Map<String, String>>? chatHistory,
  }) async {
    final url = Uri.parse(ApiConfig.askStreamEndpoint);
    final bodyMap = <String, dynamic>{'pertanyaan': query, 'top_k': topK};

    if (chatHistory != null && chatHistory.isNotEmpty) {
      bodyMap['riwayat_percakapan'] = chatHistory
          .map((m) => {
                'peran': (m['peran'] ?? 'user').toString().toLowerCase(),
                'konten': (m['konten'] ?? '').toString(),
              })
          .toList();
    }

    final request = http.Request('POST', url)
      ..headers.addAll(headers)
      ..body = json.encode(bodyMap);

    final streamedResponse = await effectiveClient
        .send(request)
        .timeout(Duration(seconds: ApiConfig.timeoutSeconds));

    final fullBody = await streamedResponse.stream.bytesToString();

    if (streamedResponse.statusCode != 200) {
      _throwForStatus(streamedResponse.statusCode, responseBody: fullBody);
    }

    String answerBuffer = '';
    List<dynamic> references = [];
    double topScore = 0.0;

    final lines = const LineSplitter().convert(fullBody);
    for (final line in lines) {
      if (!line.startsWith('data:')) continue;

      final jsonText = line.substring(5).trim();
      if (jsonText.isEmpty) continue;

      try {
        final event = json.decode(jsonText) as Map<String, dynamic>;
        final type = (event['type'] ?? '').toString();

        if (type == 'referensi') {
          references = (event['referensi'] as List?) ?? [];
          topScore = (event['skor_tertinggi'] as num?)?.toDouble() ?? 0.0;
        } else if (type == 'token') {
          answerBuffer += (event['content'] ?? '').toString();
        } else if (type == 'complete') {
          final response = event['response'] as Map<String, dynamic>?;
          if (response != null) {
            return {
              'answer': response['jawaban_llm'] ?? answerBuffer,
              'references': response['referensi'] ?? references,
              'skor_tertinggi': response['skor_tertinggi'] ?? topScore,
            };
          }
        }
      } catch (_) {
        continue;
      }
    }

    if (answerBuffer.isNotEmpty || references.isNotEmpty) {
      return {
        'answer': answerBuffer,
        'references': references,
        'skor_tertinggi': topScore,
      };
    }

    throw const NlpException('Stream response tidak valid.');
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
    final effectiveClient = client ?? http.Client();
    final shouldCloseClient = client == null;

    // WHY: Token bersifat opsional saat AUTH backend dimatikan (dev mode).
    final headers = <String, String>{'Content-Type': 'application/json'};
    final token = await _getAuthToken();
    if (token != null) {
      headers['Authorization'] = 'Bearer $token';
    }

    try {
      try {
        return await _requestStreamPrimary(
          query,
          topK: topK,
          effectiveClient: effectiveClient,
          headers: headers,
          chatHistory: chatHistory,
        );
      } on NlpCancelledException {
        rethrow;
      } catch (_) {
        return await _requestSync(
          query,
          topK: topK,
          effectiveClient: effectiveClient,
          headers: headers,
          chatHistory: chatHistory,
        );
      }
    } finally {
      // WHY: Jangan tutup client eksternal agar pembatalan tetap terkontrol.
      if (shouldCloseClient) effectiveClient.close();
    }
  }
}
