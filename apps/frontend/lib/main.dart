/// Why: File ini adalah titik masuk (entry point) utama untuk aplikasi Flutter.
/// Kegunaan & Manfaat: Melakukan inisialisasi framework, dependensi Firebase, global error handling (Zone dan ErrorWidget), serta mendefinisikan routing utama aplikasi.
/// 
/// Referensi & Dependensi:
/// - Flutter Error Handling: https://docs.flutter.dev/testing/errors

import 'dart:async';

import 'package:flutter/material.dart';
import 'package:firebase_core/firebase_core.dart';
import 'package:provider/provider.dart';
import 'firebase_options.dart';
import 'config/app_theme.dart';
import 'viewmodels/chat_viewmodel.dart';
import 'views/welcome_view.dart';
import 'views/login_view.dart';
import 'views/chat_view.dart';
import 'views/profile_view.dart';

void main() async {
  WidgetsFlutterBinding.ensureInitialized();

  ErrorWidget.builder = (FlutterErrorDetails details) {
    return Material(
      color: AppColors.backgroundDark,
      child: SafeArea(
        child: Center(
          child: Padding(
            padding: const EdgeInsets.all(20),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                const Icon(Icons.error_outline,
                    color: Colors.redAccent, size: 44),
                const SizedBox(height: 12),
                const Text(
                  'Terjadi error tampilan aplikasi.',
                  textAlign: TextAlign.center,
                  style: TextStyle(
                    color: Colors.white,
                    fontSize: 16,
                    fontWeight: FontWeight.w700,
                  ),
                ),
                const SizedBox(height: 8),
                Text(
                  details.exceptionAsString(),
                  maxLines: 4,
                  overflow: TextOverflow.ellipsis,
                  textAlign: TextAlign.center,
                  style: const TextStyle(color: Colors.white70, fontSize: 12),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  };

  await runZonedGuarded(() async {
    await Firebase.initializeApp(
      options: DefaultFirebaseOptions.currentPlatform,
    );

    FlutterError.onError = (FlutterErrorDetails details) {
      FlutterError.presentError(details);
      Zone.current.handleUncaughtError(
        details.exception,
        details.stack ?? StackTrace.current,
      );
    };

    runApp(const MyApp());
  }, (error, stackTrace) {
    debugPrint('UNCAUGHT_APP_ERROR: $error');
    debugPrint(stackTrace.toString());
  });
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return ChangeNotifierProvider(
      create: (_) => ChatViewModel(),
      child: MaterialApp(
        title: "Qur'an RAG",
        debugShowCheckedModeBanner: false,
        theme: AppTheme.app,
        initialRoute: '/',
        routes: {
          '/': (context) => const WelcomeView(),
          '/login': (context) => const LoginView(),
          '/chat': (context) => const ChatView(),
          '/profile': (context) => const ProfileView(),
        },
      ),
    );
  }
}