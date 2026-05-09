import 'package:flutter_test/flutter_test.dart';

import 'package:frontend/services/nlp_service.dart';

const _integrationBaseUrl = String.fromEnvironment(
  'INTEGRATION_BASE_URL',
  defaultValue: 'http://127.0.0.1:8000',
);
const _integrationIdToken = String.fromEnvironment(
  'INTEGRATION_ID_TOKEN',
  defaultValue: '',
);

void main() {
  test('real request above session budget returns session budget message', () async {
    final service = NlpService(
      baseUrl: _integrationBaseUrl,
      authTokenProvider: () async => _integrationIdToken.isEmpty ? null : _integrationIdToken,
    );

    final longText = 'x' * 950;
    final chatHistory = List.generate(10, (i) {
      return {
        'peran': i.isEven ? 'user' : 'ai',
        'konten': 'pesan-$i-$longText',
      };
    });

    expect(
      () => service.getAnswerFromVectorDB(
        'Tolong lanjutkan pembahasan ini.',
        chatHistory: chatHistory,
      ),
      throwsA(
        isA<NlpException>()
            .having((e) => e.statusCode, 'statusCode', 422)
            .having(
              (e) => e.message,
              'message',
              contains('mencapai batas kapasitas'),
            ),
      ),
    );
  });
}
