import 'package:flutter_test/flutter_test.dart';

import 'package:frontend/services/backend_endpoint_service.dart';
import 'package:frontend/services/nlp_service.dart';

class FixedEndpointService extends BackendEndpointService {
  final String url;
  FixedEndpointService(this.url);

  @override
  Future<String> getBaseUrl() async => url;
}

void main() {
  test('real request >9000 chars returns session budget message', () async {
    final service = NlpService(
      authTokenProvider: () async => null,
      endpointService: FixedEndpointService('http://127.0.0.1:8011'),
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

