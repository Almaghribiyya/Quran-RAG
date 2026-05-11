import 'package:flutter_test/flutter_test.dart';
import 'package:mocktail/mocktail.dart';

import 'package:frontend/config/app_messages.dart';
import 'package:frontend/models/message_model.dart';
import 'package:frontend/services/firestore_service.dart';
import 'package:frontend/services/nlp_service.dart';
import 'package:frontend/viewmodels/chat_viewmodel.dart';

class _MockFirestoreService extends Mock implements FirestoreService {}

class _FakeNlpService extends NlpService {
  _FakeNlpService({this.response, this.error})
    : super(
        baseUrl: 'http://test.local',
        authTokenProvider: () async => null,
      );

  Map<String, dynamic>? response;
  Exception? error;
  String? lastQuery;
  List<Map<String, String>>? lastChatHistory;
  int? lastSessionTotalChars;
  int? lastSessionTotalTokens;
  int calls = 0;

  @override
  Future<Map<String, dynamic>> getAnswerFromVectorDB(
    String query, {
    int topK = 3,
    client,
    List<Map<String, String>>? chatHistory,
    int? sessionTotalChars,
    int? sessionTotalTokens,
  }) async {
    calls += 1;
    lastQuery = query;
    lastChatHistory = chatHistory;
    lastSessionTotalChars = sessionTotalChars;
    lastSessionTotalTokens = sessionTotalTokens;
    if (error != null) {
      throw error!;
    }
    return response ??
        {
          'answer': 'Jawaban default',
          'references': [],
          'follow_up': '',
          'skor_tertinggi': 0.0,
        };
  }
}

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

  test('renameSession memperbarui judul sesi dan menyimpannya', () async {
    when(
      () => firestoreService.loadChatSessions('user-3'),
    ).thenAnswer((_) async => []);

    final viewModel = ChatViewModel(
      nlpService: nlpService,
      firestoreService: firestoreService,
    );

    await viewModel.loadUserSessions('user-3');
    final sessionId = viewModel.activeSessionId!;

    viewModel.renameSession(sessionId, 'Topik Sabar');

    expect(viewModel.sessions.first.title, 'Topik Sabar');
    verify(() => firestoreService.saveChatSession('user-3', any())).called(greaterThan(1));
  });

  test('requestDeleteSession dan cancelDeleteSession mengelola state konfirmasi', () {
    final viewModel = ChatViewModel(
      nlpService: nlpService,
      firestoreService: firestoreService,
    );
    final sessionId = viewModel.activeSessionId!;

    viewModel.requestDeleteSession(sessionId);
    expect(viewModel.pendingDeleteSessionId, sessionId);

    viewModel.cancelDeleteSession();
    expect(viewModel.pendingDeleteSessionId, isNull);
  });

  test('confirmDeleteSession menghapus sesi yang ditandai', () {
    final viewModel = ChatViewModel(
      nlpService: nlpService,
      firestoreService: firestoreService,
    );
    viewModel.createNewSession();
    final toDelete = viewModel.activeSessionId!;

    viewModel.requestDeleteSession(toDelete);
    viewModel.confirmDeleteSession();

    expect(viewModel.pendingDeleteSessionId, isNull);
    expect(viewModel.sessions.any((session) => session.id == toDelete), isFalse);
  });

  test('sendMessage sukses menambahkan pesan user dan jawaban AI beserta follow up', () async {
    final fakeNlpService = _FakeNlpService(
      response: {
        'answer': 'Sabar berarti menahan diri dalam ketaatan.',
        'references': [
          {
            'surah': 'Al-Baqarah',
            'nomor_surah': 2,
            'ayat': 153,
            'juz': 2,
            'halaman': 23,
            'teks_arab': '...',
            'terjemahan': '...',
          },
        ],
        'follow_up': 'Apakah Anda ingin tafsir ayatnya juga?',
        'skor_tertinggi': 0.91,
      },
    );

    final viewModel = ChatViewModel(
      nlpService: fakeNlpService,
      firestoreService: firestoreService,
    );

    viewModel.textController.text = 'Apa itu sabar?';
    viewModel.sendMessage();
    await Future<void>.delayed(const Duration(milliseconds: 20));

    expect(fakeNlpService.calls, 1);
    expect(fakeNlpService.lastQuery, 'Apa itu sabar?');
    expect(viewModel.currentChat, hasLength(2));
    expect(viewModel.currentChat.first.sender, MessageSender.user);
    expect(viewModel.currentChat.last.sender, MessageSender.ai);
    expect(viewModel.currentChat.last.followUp, 'Apakah Anda ingin tafsir ayatnya juga?');
    expect(viewModel.currentChat.last.verseReferences, hasLength(1));
    expect(viewModel.lastError, isNull);
    expect(viewModel.isLoading, isFalse);
  });

  test('sendMessage mengaktifkan requiresReLogin saat backend mengembalikan 401', () async {
    final fakeNlpService = _FakeNlpService(
      error: const NlpException(
        'Sesi login telah berakhir. Silakan login ulang.',
        statusCode: 401,
      ),
    );

    final viewModel = ChatViewModel(
      nlpService: fakeNlpService,
      firestoreService: firestoreService,
    );

    viewModel.textController.text = 'Apa itu sabar?';
    viewModel.sendMessage();
    await Future<void>.delayed(const Duration(milliseconds: 20));

    expect(viewModel.requiresReLogin, isTrue);
    expect(viewModel.lastError, contains('login ulang'));
    expect(viewModel.currentChat.last.text, contains('login ulang'));
  });

  test('sendMessage menghentikan request yang melebihi budget sesi sebelum memanggil service', () async {
    final fakeNlpService = _FakeNlpService();
    final viewModel = ChatViewModel(
      nlpService: fakeNlpService,
      firestoreService: firestoreService,
    );

    viewModel.textController.text = 'a' * 40000;
    viewModel.sendMessage();
    await Future<void>.delayed(const Duration(milliseconds: 20));

    expect(fakeNlpService.calls, 0);
    expect(viewModel.lastError, AppMessages.sessionBudgetExceeded);
    expect(viewModel.currentChat.last.text, AppMessages.sessionBudgetExceeded);
  });

  test('editUserMessage mengaktifkan mode edit dan deleteMessage menghapus pasangan user-ai', () {
    final viewModel = ChatViewModel(
      nlpService: nlpService,
      firestoreService: firestoreService,
    );
    final session = viewModel.sessions.first;
    session.messages.addAll([
      MessageModel(
        id: 'u1',
        text: 'Apa itu sabar?',
        sender: MessageSender.user,
        timestamp: DateTime(2026, 5, 1),
      ),
      MessageModel(
        id: 'a1',
        text: 'Sabar adalah menahan diri.',
        sender: MessageSender.ai,
        timestamp: DateTime(2026, 5, 1),
      ),
    ]);

    viewModel.editUserMessage(0);
    expect(viewModel.isEditingMessage, isTrue);
    expect(viewModel.textController.text, 'Apa itu sabar?');

    viewModel.deleteMessage(0);
    expect(viewModel.currentChat, isEmpty);
  });
}
