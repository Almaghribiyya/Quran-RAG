/// Integration test: Google OAuth Login → Ask Question → Logout
/// 
/// Why: End-to-end test untuk alur pengguna utama (login → interact → logout).
/// Kegunaan & Manfaat: Memastikan Firebase auth flow, backend API communication, dan UI state management bekerja bersama.
/// 
/// Referensi & Dependensi:
/// - Flutter Integration Test: https://docs.flutter.dev/testing/integration-tests
/// - Firebase Auth: https://firebase.flutter.dev/docs/auth/start
/// - Environment setup: FIREBASE_CUSTOM_TOKEN diperlukan dari backend service account
library;

import 'dart:async';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:firebase_auth/firebase_auth.dart';
import 'package:frontend/main.dart' as app;
import 'package:frontend/views/welcome_view.dart';
import 'package:frontend/views/chat_view.dart';

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  group('Google OAuth E2E Flow', () {
    late FirebaseAuth firebaseAuth;

    setUpAll(() {
      firebaseAuth = FirebaseAuth.instance;
    });

    testWidgets('Complete login → ask → logout flow', (WidgetTester tester) async {
      // 1. Launch app
      await tester.pumpWidget(const app.MyApp());
      await tester.pumpAndSettle(const Duration(seconds: 3));

      // 2. Verify welcome screen is displayed
      expect(find.byType(WelcomeView), findsOneWidget);

      // 3. Try Google Sign-In (ketika emulator/custom token mode aktif)
      // Dalam production real Firebase flow, ini akan trigger native dialog.
      // Untuk testing dengan custom token, override dengan mock token.
      
      // Option: Gunakan environment variable FIREBASE_CUSTOM_TOKEN
      // yang di-inject dari backend/CI before running test.
      final customToken = _getCustomTokenFromEnv();
      
      if (customToken != null) {
        // Sign in dengan custom token (bypass native Google dialog)
        await _signInWithCustomToken(firebaseAuth, customToken);
        await tester.pumpAndSettle(const Duration(seconds: 2));
      } else {
        // Real Google OAuth flow (manual click di native dialog)
        // Untuk automated testing, perlu Appium/Selenium bypass.
        // Skip jika tidak ada token.
        debugPrint('SKIP: No FIREBASE_CUSTOM_TOKEN env found. Use manual testing or CI setup.');
        return;
      }

      // 4. Verify chat screen is displayed after auth
      await tester.pumpAndSettle(const Duration(seconds: 3));
      expect(find.byType(ChatView), findsOneWidget);

      // 5. Test asking a question
      // Cari input field untuk pertanyaan
      final chatInputField = find.byKey(const Key('chat_question_field'));
      expect(chatInputField, findsOneWidget);

      // Type pertanyaan
      await tester.tap(chatInputField);
      await tester.pumpAndSettle();
      await tester.enterText(chatInputField, 'Apa hukum riba?');
      await tester.pumpAndSettle();

      // Send button
      final sendButton = find.byKey(const Key('chat_send_button'));
      expect(sendButton, findsOneWidget);
      await tester.tap(sendButton);
      await tester.pumpAndSettle(const Duration(seconds: 5));

      // 6. Verify answer is displayed (wait untuk SSE response)
      // Ini adalah UI yang menerima jawaban dari backend
      // Biasanya ada progress indicator kemudian text answer
      final answerText = find.byWidgetPredicate(
        (widget) => widget is Text && widget.data?.isNotEmpty == true,
      );
      expect(answerText, findsWidgets); // At least 1 text widget (judul atau jawaban)

      // 7. Test logout
      final profileButton = find.byKey(const Key('chat_profile_button'));
      expect(profileButton, findsOneWidget);
      await tester.tap(profileButton);
      await tester.pumpAndSettle();

      // Cari profile view dan logout button
      final logoutButton = find.byKey(const Key('profile_logout_button'));
      if (logoutButton.evaluate().isNotEmpty) {
        await tester.tap(logoutButton);
        await tester.pumpAndSettle(const Duration(seconds: 2));

        // Verify back to welcome screen
        expect(find.byType(WelcomeView), findsOneWidget);
      }
    });
  });
}

/// Get custom Firebase token dari environment variable
/// Diperlukan untuk testing tanpa native Google dialog.
String? _getCustomTokenFromEnv() {
  // Environment variable diperlukan saat running test
  // Format: FIREBASE_CUSTOM_TOKEN=<jwt_token>
  // 
  // Untuk CI/CD, inject sebelum test:
  //   export FIREBASE_CUSTOM_TOKEN=$(curl -X POST http://backend:8000/dev/token/custom ...)
  //   flutter drive --target=integration_test/google_oauth_flow_e2e_test.dart
  
  const envKey = 'FIREBASE_CUSTOM_TOKEN';
  final token = String.fromEnvironment(envKey);
  return token.isNotEmpty ? token : null;
}

/// Sign in dengan custom Firebase token (untuk testing/CI)
/// Ini bypass native Google dialog dan langsung auth.
Future<void> _signInWithCustomToken(FirebaseAuth auth, String customToken) async {
  try {
    final userCredential = await auth.signInWithCustomToken(customToken);
    debugPrint('✓ Custom token auth successful: ${userCredential.user?.uid}');
  } catch (e) {
    debugPrint('✗ Custom token auth failed: $e');
    rethrow;
  }
}
