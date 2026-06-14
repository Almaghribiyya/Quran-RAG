/// Why: File ini merupakan layer service utama untuk berinteraksi dengan API RAG Backend.
/// Kegunaan & Manfaat: Menyediakan boundary tunggal (Single Responsibility) untuk memanggil model LLM, memparsing Server-Sent Events (SSE), menangani autentikasi token, serta melontarkan domain-specific exceptions.
///
/// Referensi & Dependensi:
/// - Dart HTTP Package: https://pub.dev/packages/http
/// - Server-Sent Events (SSE): https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events
library;

import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:firebase_auth/firebase_auth.dart';
import 'package:http/http.dart' as http;

import '../config/api_config.dart';
import '../config/app_messages.dart';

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
  static const String _sessionBudgetExceededMessage =
      AppMessages.sessionBudgetExceeded;

  final String baseUrl;
  final Future<String?> Function()? _authTokenProvider;

  NlpService({String? baseUrl, Future<String?> Function()? authTokenProvider})
    : baseUrl = baseUrl ?? ApiConfig.baseUrl,
      _authTokenProvider = authTokenProvider;

  // WHY: Pesan exception dari package http/dart:io tidak konsisten lintas platform.
  // Normalisasi ini mencegah aksi Stop user salah ditampilkan sebagai error jaringan.
  bool _looksLikeClientCancellation(Object error) {
    final text = error.toString().toLowerCase();
    return text.contains('client is closed') ||
        text.contains('request cancelled') ||
        text.contains('request canceled') ||
        text.contains('cancelled') ||
        text.contains('canceled') ||
        text.contains('operation was cancelled') ||
        text.contains('operation was canceled') ||
        text.contains('connection closed');
  }

  // WHY: Injection `authTokenProvider` menjaga testability tanpa Firebase nyata.
  // Ref: docs/commenting-guidelines.md (hindari hard dependency di test unit).
  Future<String?> _getAuthToken() async {
    final authTokenProvider = _authTokenProvider;
    if (authTokenProvider != null) return authTokenProvider();
    final user = FirebaseAuth.instance.currentUser;
    if (user == null) return null;
    return await user.getIdToken(true);
  }

  /// Memparsing error validasi Pydantic. Tujuan: Mengubah error teknis 422 menjadi pesan UI yang ramah pengguna.
  String _messageFrom422(String? responseBody) {
    if (responseBody == null || responseBody.trim().isEmpty) {
      return AppMessages.invalidRequestFallback;
    }

    try {
      final decoded = json.decode(responseBody);
      final directMessage = (decoded is Map<String, dynamic>)
          ? (decoded['message'] ?? '').toString().trim()
          : '';
      if (directMessage.isNotEmpty) {
        return directMessage;
      }

      final detail = decoded is Map<String, dynamic> ? decoded['detail'] : null;

      if (detail is Map<String, dynamic>) {
        final code = (detail['code'] ?? '').toString().trim().toLowerCase();
        final message = (detail['message'] ?? '').toString().trim();
        if (code == 'session_budget_exceeded') {
          return message.isNotEmpty ? message : _sessionBudgetExceededMessage;
        }
      }

      // Deteksi struktur array dari error validasi field Pydantic (Field-level Validation Error)
      if (detail is List && detail.isNotEmpty) {
        final first = detail.first;
        if (first is Map<String, dynamic>) {
          final loc =
              (first['loc'] as List?)
                  ?.map((item) => item.toString())
                  .join('.')
                  .toLowerCase() ??
              '';
          final msg = (first['msg'] ?? '').toString().toLowerCase();
          final ctx = first['ctx'] is Map<String, dynamic>
              ? first['ctx'] as Map<String, dynamic>
              : const <String, dynamic>{};

          // Pemetaan pesan kesalahan spesifik untuk field input pertanyaan pengguna
          if (loc.contains('pertanyaan')) {
            final minLength = (ctx['min_length'] as num?)?.toInt() ?? 0;
            final maxLength = (ctx['max_length'] as num?)?.toInt() ?? 0;

            if (msg.contains('at least') || msg.contains('too short')) {
              if (minLength > 1) {
                return AppMessages.minimumQuestionLength(minLength);
              }
              return 'Pertanyaan belum boleh kosong. Silakan tulis pertanyaan Anda terlebih dahulu.';
            }
            if (msg.contains('at most') || msg.contains('too long')) {
              return AppMessages.maximumQuestionLength(
                maxLength > 0 ? maxLength : 500,
              );
            }
            return 'Format pertanyaan tidak valid. Silakan periksa input Anda.';
          }

          if (loc.contains('top_k')) {
            return 'Nilai top_k tidak valid. Gunakan angka antara 1 sampai 5.';
          }

          if (loc.contains('riwayat_percakapan')) {
            return 'Format riwayat percakapan tidak valid. Silakan mulai sesi baru lalu kirim ulang pertanyaan Anda.';
          }

          if (loc.contains('session_total_chars')) {
            return 'Informasi panjang sesi tidak valid. Silakan kirim ulang pertanyaan Anda.';
          }

          if (loc.contains('session_total_tokens')) {
            return 'Informasi token sesi tidak valid. Silakan kirim ulang pertanyaan Anda.';
          }
        }
      }

      final directDetail = (decoded is Map<String, dynamic>)
          ? (decoded['detail'] ?? '').toString().trim()
          : '';
      if (directDetail.isNotEmpty &&
          directDetail.toLowerCase() != 'unprocessable entity') {
        return directDetail;
      }

    } catch (_) {}

    return AppMessages.invalidRequestFallback;
  }

  // Mengurai pesan kesalahan terstruktur dari body respons server.
  // Tujuan: Mengekstrak string deskripsi galat yang tertanam di dalam kunci JSON 'message' atau 'detail'.
  String _messageFromErrorBody(String? responseBody) {
    if (responseBody == null || responseBody.trim().isEmpty) {
      return '';
    }
    try {
      final decoded = json.decode(responseBody);
      if (decoded is Map<String, dynamic>) {
        final message = (decoded['message'] ?? '').toString().trim();
        if (message.isNotEmpty) return message;

        final detail = decoded['detail'];
        if (detail is String && detail.trim().isNotEmpty) {
          return detail.trim();
        }
        if (detail is Map<String, dynamic>) {
          final nestedMessage = (detail['message'] ?? '').toString().trim();
          if (nestedMessage.isNotEmpty) return nestedMessage;
        }
      }
    } catch (_) {}
    return '';
  }

  // Melontarkan NlpException spesifik yang disesuaikan dengan kode status HTTP server.
  // Tujuan: Mengonversi kode respons standaran (401, 429, 422) menjadi objek eksepsi buatan lokal dengan pesan terjemahan ramah pengguna.
  Never _throwForStatus(int statusCode, {String? responseBody}) {
    if (statusCode == 401) {
      final message =
          _messageFromErrorBody(responseBody).isNotEmpty
              ? _messageFromErrorBody(responseBody)
              : AppMessages.loginExpired;
      throw NlpException(message, statusCode: 401);
    }

    if (statusCode == 429) {
      final message =
          _messageFromErrorBody(responseBody).isNotEmpty
              ? _messageFromErrorBody(responseBody)
              : AppMessages.rateLimitExceeded;
      throw NlpException(message, statusCode: 429);
    }

    if (statusCode == 422) {
      throw NlpException(_messageFrom422(responseBody), statusCode: 422);
    }

    final directMessage = _messageFromErrorBody(responseBody);
    throw NlpException(
      directMessage.isNotEmpty
          ? directMessage
          : AppMessages.serverStatusError(statusCode),
      statusCode: statusCode,
    );
  }

  /// Mengeksekusi HTTP POST ke backend dan memparsing stream SSE. Tujuan: Menampilkan kata demi kata (typing effect).
  Future<Map<String, dynamic>> _requestStreamPrimary(
    String query, {
    required int topK,
    required http.Client effectiveClient,
    required Map<String, String> headers,
    List<Map<String, String>>? chatHistory,
    int? sessionTotalChars,
    int? sessionTotalTokens,
  }) async {
    final normalizedBaseUrl = baseUrl.endsWith('/')
        ? baseUrl.substring(0, baseUrl.length - 1)
        : baseUrl;
    final url = Uri.parse('$normalizedBaseUrl/api/ask/stream');
    final bodyMap = <String, dynamic>{'pertanyaan': query, 'top_k': topK};

    // Serialisasi map riwayat obrolan masa lalu jika tersedia ke dalam skema payload request
    if (chatHistory != null && chatHistory.isNotEmpty) {
      bodyMap['riwayat_percakapan'] = chatHistory
          .map(
            (m) => {
              'peran': (m['peran'] ?? 'user').toString().toLowerCase(),
              'konten': (m['konten'] ?? '').toString(),
            },
          )
          .toList();
    }
    if (sessionTotalChars != null && sessionTotalChars > 0) {
      bodyMap['session_total_chars'] = sessionTotalChars;
    }
    if (sessionTotalTokens != null && sessionTotalTokens > 0) {
      bodyMap['session_total_tokens'] = sessionTotalTokens;
    }

    final request = http.Request('POST', url)
      ..headers.addAll(headers)
      ..body = json.encode(bodyMap);

    // Mengirimkan request secara asinkronus ke gateway API backend dengan limitasi interupsi batas waktu
    final streamedResponse = await effectiveClient
        .send(request)
        .timeout(Duration(seconds: ApiConfig.timeoutSeconds));

    final fullBody = await streamedResponse.stream.bytesToString();

    // Validasi kode status utama sebelum memproses pembacaan chunk data stream lebih jauh
    if (streamedResponse.statusCode != 200) {
      _throwForStatus(streamedResponse.statusCode, responseBody: fullBody);
    }

    String answerBuffer = '';
    List<dynamic> references = [];
    double topScore = 0.0;

    // Segmentasi teks per baris (line breaking) untuk mengisolasi baris data Server-Sent Events
    final lines = const LineSplitter().convert(fullBody);
    for (final line in lines) {
      if (!line.startsWith('data:')) continue;

      final jsonText = line.substring(5).trim();
      if (jsonText.isEmpty) continue;

      try {
        final event = json.decode(jsonText) as Map<String, dynamic>;
        final type = (event['type'] ?? '').toString();

        // Mengarahkan hasil data event sejalan dengan tipe muatan (event dispatcher loop)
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
              'follow_up': response['follow_up'] ?? '',
              'skor_tertinggi': response['skor_tertinggi'] ?? topScore,
            };
          }
        }
      } catch (_) {
        // Abaikan fragmen json korup sekunder agar tidak merusak keberlanjutan rekonstruksi teks stream utama
        continue;
      }
    }

    // Blok pengaman akhir (recovery block) jika sse close terpicu tanpa didahului event bertipe 'complete'
    if (answerBuffer.isNotEmpty || references.isNotEmpty) {
      return {
        'answer': answerBuffer,
        'references': references,
        'follow_up': '',
        'skor_tertinggi': topScore,
      };
    }

    throw const NlpException(AppMessages.invalidStreamResponse);
  }

  // WHY: Endpoint tunggal memakai SSE agar arsitektur lebih sederhana.
  // WARNING: `client` yang di-pass dari luar tidak ditutup di sini karena
  // lifecycle dimiliki pemanggil (dipakai untuk fitur Stop Response).
  Future<Map<String, dynamic>> getAnswerFromVectorDB(
    String query, {
    int topK = 3,
    http.Client? client,
    List<Map<String, String>>? chatHistory,
    int? sessionTotalChars,
    int? sessionTotalTokens,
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
          sessionTotalChars: sessionTotalChars,
          sessionTotalTokens: sessionTotalTokens,
        );
      } on http.ClientException catch (e) {
        if (_looksLikeClientCancellation(e)) {
          throw const NlpCancelledException();
        }
        throw const NlpException(
          AppMessages.connectionFailed,
        );
      } on TimeoutException {
        throw const NlpException(
          AppMessages.timeout,
        );
      } on SocketException {
        throw const NlpException(
          AppMessages.connectionFailed,
        );
      } on NlpCancelledException {
        rethrow;
      } on NlpException {
        rethrow;
      } catch (e) {
        if (_looksLikeClientCancellation(e)) {
          throw const NlpCancelledException();
        }
        throw const NlpException(AppMessages.serviceUnavailable);
      }
    } finally {
      // WHY: Jangan tutup client eksternal agar pembatalan tetap terkontrol.
      if (shouldCloseClient) effectiveClient.close();
    }
  }
}