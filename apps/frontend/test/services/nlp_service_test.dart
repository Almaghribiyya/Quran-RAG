import 'dart:convert';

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
}
