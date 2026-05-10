import 'package:flutter_test/flutter_test.dart';
import 'package:mocktail/mocktail.dart';

import 'package:frontend/models/message_model.dart';
import 'package:frontend/services/firestore_service.dart';
import 'package:frontend/services/nlp_service.dart';
import 'package:frontend/viewmodels/chat_viewmodel.dart';

class _MockFirestoreService extends Mock implements FirestoreService {}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  late _MockFirestoreService firestoreService;
  late NlpService nlpService;

  setUpAll(() {
    registerFallbackValue(
      ChatSession(
        id: 'fallback-session',
        title: 'Obrolan Baru',
        messages: const [],
        createdAt: DateTime(2026, 1, 1),
      ),
    );
  });

  setUp(() {
    firestoreService = _MockFirestoreService();
    nlpService = NlpService(
      baseUrl: 'http://test.local',
      authTokenProvider: () async => null,
    );

    when(() => firestoreService.saveChatSession(any(), any())).thenAnswer((
      _,
    ) async {});
    when(() => firestoreService.deleteChatSession(any(), any())).thenAnswer((
      _,
    ) async {});
  });

  test(
    'loadUserSessions memilih sesi kosong yang sudah ada tanpa membuat sesi baru',
    () async {
      final loadedSessions = [
        ChatSession(
          id: 'used-session',
          title: 'Sudah dipakai',
          messages: [
            MessageModel(
              id: 'msg-1',
              text: 'Assalamualaikum',
              sender: MessageSender.user,
              timestamp: DateTime(2026, 5, 1),
            ),
          ],
          createdAt: DateTime(2026, 5, 1),
        ),
        ChatSession(
          id: 'empty-session',
          title: 'Obrolan Baru',
          messages: const [],
          createdAt: DateTime(2026, 4, 30),
        ),
      ];
      when(
        () => firestoreService.loadChatSessions('user-1'),
      ).thenAnswer((_) async => loadedSessions);

      final viewModel = ChatViewModel(
        nlpService: nlpService,
        firestoreService: firestoreService,
      );

      await viewModel.loadUserSessions('user-1');

      expect(viewModel.sessions.length, 2);
      expect(viewModel.activeSessionId, 'empty-session');
      verify(() => firestoreService.loadChatSessions('user-1')).called(1);
      verifyNever(() => firestoreService.saveChatSession(any(), any()));
    },
  );

  test(
    'loadUserSessions tidak menambah sesi kosong baru jika seed lokal sudah ada',
    () async {
      when(
        () => firestoreService.loadChatSessions('user-2'),
      ).thenAnswer((_) async => []);

      final viewModel = ChatViewModel(
        nlpService: nlpService,
        firestoreService: firestoreService,
      );
      final initialSessionId = viewModel.activeSessionId;

      await viewModel.loadUserSessions('user-2');

      expect(viewModel.sessions.length, 1);
      expect(viewModel.activeSessionId, initialSessionId);
      verify(() => firestoreService.saveChatSession('user-2', any())).called(1);
    },
  );

  test('clearAllSessions tidak otomatis membuat sesi baru', () {
    final viewModel = ChatViewModel(
      nlpService: nlpService,
      firestoreService: firestoreService,
    );

    viewModel.clearAllSessions();

    expect(viewModel.sessions, isEmpty);
    expect(viewModel.activeSessionId, isNull);
  });
}
