import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

import 'package:frontend/services/nlp_service.dart';

void main() {
  test('menyertakan token auth dan mem-parsing SSE jawaban', () async {
    String? authorizationHeader;

    final client = MockClient((request) async {
      authorizationHeader = request.headers['Authorization'];
      final body = json.decode(request.body) as Map<String, dynamic>;

      expect(request.url.path, '/api/ask/stream');
      expect(body['pertanyaan'], 'Apa itu sabar?');
      expect(body['top_k'], 3);

      return http.Response(
        [
          'data: {"type":"referensi","referensi":[{"surah":"Al-Baqarah","ayat":153}],"skor_tertinggi":0.92}',
          'data: {"type":"token","content":"Sabar berarti menahan diri."}',
          'data: {"type":"complete","response":{"jawaban_llm":"Sabar berarti menahan diri.","referensi":[{"surah":"Al-Baqarah","ayat":153}],"skor_tertinggi":0.92}}',
        ].join('\n\n'),
        200,
        headers: {'content-type': 'text/event-stream'},
      );
    });

    final service = NlpService(
      baseUrl: 'http://test.local',
      authTokenProvider: () async => 'token-123',
    );

    final result = await service.getAnswerFromVectorDB(
      'Apa itu sabar?',
      client: client,
    );

    expect(authorizationHeader, 'Bearer token-123');
    expect(result['answer'], 'Sabar berarti menahan diri.');
    expect((result['references'] as List).length, 1);
    expect(result['skor_tertinggi'], 0.92);
  });

  test('mengirim riwayat percakapan dan budget sesi ke backend', () async {
    Map<String, dynamic>? sentBody;

    final client = MockClient((request) async {
      sentBody = json.decode(request.body) as Map<String, dynamic>;
      return http.Response(
        'data: {"type":"complete","response":{"jawaban_llm":"Ringkas","referensi":[],"follow_up":"Lanjut?","skor_tertinggi":0.55}}',
        200,
        headers: {'content-type': 'text/event-stream'},
      );
    });

    final service = NlpService(
      baseUrl: 'http://test.local',
      authTokenProvider: () async => null,
    );

    final result = await service.getAnswerFromVectorDB(
      'Apa itu sabar?',
      client: client,
      topK: 4,
      chatHistory: const [
        {'peran': 'user', 'konten': 'Apa makna sabar?'},
        {'peran': 'ai', 'konten': 'Sabar adalah menahan diri.'},
      ],
      sessionTotalChars: 120,
      sessionTotalTokens: 30,
    );

    expect(sentBody?['top_k'], 4);
    expect(sentBody?['riwayat_percakapan'], hasLength(2));
    expect(sentBody?['session_total_chars'], 120);
    expect(sentBody?['session_total_tokens'], 30);
    expect(result['follow_up'], 'Lanjut?');
  });

  test('mengubah status 401 menjadi instruksi login ulang', () async {
    final client = MockClient((_) async {
      return http.Response(
        json.encode({
          'detail': 'Sesi login telah berakhir. Silakan login ulang.',
        }),
        401,
        headers: {'content-type': 'application/json'},
      );
    });

    final service = NlpService(
      baseUrl: 'http://test.local',
      authTokenProvider: () async => null,
    );

    expect(
      () => service.getAnswerFromVectorDB('Apa itu sabar?', client: client),
      throwsA(
        isA<NlpException>()
            .having((e) => e.statusCode, 'statusCode', 401)
            .having((e) => e.message, 'message', contains('login ulang')),
      ),
    );
  });

  test('mengubah status 429 menjadi pesan rate limit yang ramah', () async {
    final client = MockClient((_) async {
      return http.Response(
        json.encode({
          'message': 'Terlalu banyak permintaan. Tunggu sebentar lalu coba lagi.',
        }),
        429,
        headers: {'content-type': 'application/json'},
      );
    });

    final service = NlpService(
      baseUrl: 'http://test.local',
      authTokenProvider: () async => null,
    );

    expect(
      () => service.getAnswerFromVectorDB('Apa itu sabar?', client: client),
      throwsA(
        isA<NlpException>()
            .having((e) => e.statusCode, 'statusCode', 429)
            .having((e) => e.message, 'message', contains('Terlalu banyak')),
      ),
    );
  });

  test('mengubah status 422 session budget menjadi pesan spesifik', () async {
    final client = MockClient((_) async {
      return http.Response(
        json.encode({
          'detail': {
            'code': 'session_budget_exceeded',
            'message':
                'Sesi obrolan ini sudah mencapai batas kapasitas agar percakapan tetap stabil. Silakan lanjutkan dengan membuat sesi obrolan baru.',
          },
        }),
        422,
        headers: {'content-type': 'application/json'},
      );
    });

    final service = NlpService(
      baseUrl: 'http://test.local',
      authTokenProvider: () async => null,
    );

    expect(
      () => service.getAnswerFromVectorDB('Apa itu sabar?', client: client),
      throwsA(
        isA<NlpException>()
            .having((e) => e.statusCode, 'statusCode', 422)
            .having((e) => e.message, 'message', contains('batas kapasitas')),
      ),
    );
  });

  test('mengubah status 422 validasi top_k menjadi pesan yang jelas', () async {
    final client = MockClient((_) async {
      return http.Response(
        json.encode({
          'detail': [
            {
              'loc': ['body', 'top_k'],
              'msg': 'Input should be less than or equal to 5',
            },
          ],
        }),
        422,
        headers: {'content-type': 'application/json'},
      );
    });

    final service = NlpService(
      baseUrl: 'http://test.local',
      authTokenProvider: () async => null,
    );

    expect(
      () => service.getAnswerFromVectorDB('Apa itu sabar?', client: client),
      throwsA(
        isA<NlpException>().having(
          (e) => e.message,
          'message',
          'Nilai top_k tidak valid. Gunakan angka antara 1 sampai 5.',
        ),
      ),
    );
  });

  test('melempar pesan respons tidak valid bila SSE kosong', () async {
    final client = MockClient((_) async {
      return http.Response(
        'event: ping\n\n',
        200,
        headers: {'content-type': 'text/event-stream'},
      );
    });

    final service = NlpService(
      baseUrl: 'http://test.local',
      authTokenProvider: () async => null,
    );

    expect(
      () => service.getAnswerFromVectorDB('Apa itu sabar?', client: client),
      throwsA(
        isA<NlpException>().having(
          (e) => e.message,
          'message',
          'Respons server tidak valid.',
        ),
      ),
    );
  });

  test('mengubah SocketException menjadi pesan koneksi gagal', () async {
    final client = MockClient((_) async {
      throw const SocketException('Failed host lookup');
    });

    final service = NlpService(
      baseUrl: 'http://test.local',
      authTokenProvider: () async => null,
    );

    expect(
      () => service.getAnswerFromVectorDB('Apa itu sabar?', client: client),
      throwsA(
        isA<NlpException>().having(
          (e) => e.message,
          'message',
          'Koneksi gagal. Periksa koneksi internet Anda.',
        ),
      ),
    );
  });
}
