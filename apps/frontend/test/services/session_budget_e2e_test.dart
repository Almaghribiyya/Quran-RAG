import 'package:flutter_test/flutter_test.dart';

import 'package:frontend/services/backend_endpoint_service.dart';
import 'package:frontend/services/nlp_service.dart';

const _smokeBaseUrl = String.fromEnvironment(
  'SMOKE_BASE_URL',
  defaultValue: 'http://127.0.0.1:8011',
);
const _smokeIdToken = String.fromEnvironment(
  'SMOKE_ID_TOKEN',
  defaultValue: '',
);

class FixedEndpointService extends BackendEndpointService {
  final String url;
  FixedEndpointService(this.url);

  @override
  Future<String> getBaseUrl() async => url;
}

void main() {
  test('real request >9000 chars returns session budget message', () async {
    final service = NlpService(
      authTokenProvider: () async => _smokeIdToken.isEmpty ? null : _smokeIdToken,
      endpointService: FixedEndpointService(_smokeBaseUrl),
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
