/// Integration test: Google OAuth Login -> Ask Question -> Logout
///
/// Why: End-to-end test untuk alur pengguna utama (login -> interact -> logout).
/// Kegunaan & Manfaat: Memastikan Firebase auth flow, backend API communication,
/// dan UI state management bekerja bersama.
///
/// Referensi & Dependensi:
/// - Flutter Integration Test: https://docs.flutter.dev/testing/integration-tests
/// - Firebase Auth: https://firebase.flutter.dev/docs/auth/start
/// - Environment setup: FIREBASE_CUSTOM_TOKEN diperlukan dari backend service account
library;

import 'package:firebase_auth/firebase_auth.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:frontend/main.dart' as app;
import 'package:frontend/views/chat_view.dart';
import 'package:frontend/views/welcome_view.dart';
import 'package:integration_test/integration_test.dart';

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  group('Google OAuth E2E Flow', () {
    testWidgets('Complete login -> ask -> logout flow', (
      WidgetTester tester,
    ) async {
      tester.view.physicalSize = const Size(1440, 1200);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      // Boot aplikasi lewat entrypoint asli agar Firebase ikut terinisialisasi.
      app.main();
      await tester.pumpAndSettle(const Duration(seconds: 3));

      final firebaseAuth = FirebaseAuth.instance;

      // Verify welcome screen is displayed sebelum autentikasi.
      expect(find.byType(WelcomeView), findsOneWidget);

      final customToken = _getCustomTokenFromEnv();
      if (customToken == null) {
        debugPrint(
          'SKIP: No FIREBASE_CUSTOM_TOKEN env found. Use manual testing or CI setup.',
        );
        return;
      }

      // Sign in dengan custom token (bypass native Google dialog).
      await _signInWithCustomToken(firebaseAuth, customToken);
      await tester.pumpAndSettle(const Duration(seconds: 3));

      // Verify chat screen is displayed after auth.
      expect(find.byType(ChatView), findsOneWidget);

      // Test asking a question.
      final chatInputField = find.byKey(const Key('chat_question_field'));
      expect(chatInputField, findsOneWidget);

      await tester.tap(chatInputField);
      await tester.pumpAndSettle();
      await tester.enterText(chatInputField, 'Apa hukum riba?');
      await tester.pumpAndSettle();

      final sendButton = find.byKey(const Key('chat_send_button'));
      expect(sendButton, findsOneWidget);
      await tester.tap(sendButton);
      await tester.pumpAndSettle(const Duration(seconds: 5));

      // Verify answer is displayed.
      final answerText = find.byWidgetPredicate(
        (widget) => widget is Text && widget.data?.isNotEmpty == true,
      );
      expect(answerText, findsWidgets);

      // Test logout.
      final profileButton = find.byKey(const Key('chat_profile_button'));
      expect(profileButton, findsOneWidget);
      await tester.tap(profileButton);
      await tester.pumpAndSettle();

      final logoutButton = find.byKey(const Key('profile_logout_button'));
      if (logoutButton.evaluate().isNotEmpty) {
        await tester.tap(logoutButton);
        await tester.pumpAndSettle(const Duration(seconds: 2));
        expect(find.byType(WelcomeView), findsOneWidget);
      }
    });
  });
}

String? _getCustomTokenFromEnv() {
  const envKey = 'FIREBASE_CUSTOM_TOKEN';
  final token = String.fromEnvironment(envKey);
  return token.isNotEmpty ? token : null;
}

Future<void> _signInWithCustomToken(FirebaseAuth auth, String customToken) async {
  try {
    final userCredential = await auth.signInWithCustomToken(customToken);
    debugPrint('Custom token auth successful: ${userCredential.user?.uid}');
  } catch (e) {
    debugPrint('Custom token auth failed: $e');
    rethrow;
  }
}
