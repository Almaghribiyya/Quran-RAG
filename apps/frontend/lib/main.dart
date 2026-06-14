/// Why: File ini adalah titik masuk (entry point) utama untuk aplikasi Flutter.
/// Kegunaan & Manfaat: Melakukan inisialisasi framework, dependensi Firebase, global error handling (Zone dan ErrorWidget), serta mendefinisikan routing utama aplikasi.
/// 
/// Referensi & Dependensi:
/// - Flutter Error Handling: https://docs.flutter.dev/testing/errors
library;

import 'dart:async';

import 'package:flutter/material.dart';
import 'package:firebase_core/firebase_core.dart';
import 'package:provider/provider.dart';
import 'firebase_options.dart';
import 'config/app_theme.dart';
import 'viewmodels/chat_viewmodel.dart';
import 'views/auth_state_gate.dart';
import 'views/chat_view.dart';
import 'views/profile_view.dart';

void main() async {
  // Memastikan binding framework Flutter telah siap sebelum mengeksekusi operasi asinkronus awal.
  // Tujuan: Menghindari crash saat inisialisasi plugin native (seperti Firebase) sebelum loop UI berjalan.
  WidgetsFlutterBinding.ensureInitialized();

  // Kustomisasi global komponen UI penanganan eror rendering (render-phase error interceptor).
  // Tujuan: Menggantikan layar merah bawaan Flutter (Red Screen of Death) dengan tampilan eror yang ramah bagi pengguna akhir (user-friendly).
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
                // Ekstraksi pesan pengecualian tekstual untuk kebutuhan debug visual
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

  // Membungkus seluruh runtime aplikasi ke dalam sandboxed lingkungan asinkronus (Zone).
  // Tujuan: Menangkap dan mencatat semua eror asinkronus yang tidak tertangkap oleh try-catch lokal (Anti-Crash Guard).
  await runZonedGuarded(() async {
    // Inisialisasi konfigurasi dependensi layanan eksternal Firebase Cloud secara multi-platform
    await Firebase.initializeApp(
      options: DefaultFirebaseOptions.currentPlatform,
    );

    // Intersepsi penanganan eror internal framework Flutter (Flutter-specific error pipe).
    // Tujuan: Meneruskan visualisasi eror ke konsol lokal sekaligus melempar objek pengecualian ke dalam pelacak Zone aktif.
    FlutterError.onError = (FlutterErrorDetails details) {
      FlutterError.presentError(details);
      Zone.current.handleUncaughtError(
        details.exception,
        details.stack ?? StackTrace.current,
      );
    };

    // Meluncurkan pohon komponen utama aplikasi Flutter setelah seluruh pre-requisite infrastructure terpenuhi
    runApp(const MyApp());
  }, (error, stackTrace) {
    // Blok penanganan pusat (centralized callback) untuk menangkap luapan eror yang tidak tertangani (uncaught asynchronous errors)
    debugPrint('UNCAUGHT_APP_ERROR: $error');
    debugPrint(stackTrace.toString());
  });
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    // Injeksi State Management Provider di tingkat akar (root level layout injection).
    // Tujuan: Menyediakan instansiasi objek `ChatViewModel` secara global agar status state RAG Chat dapat diakses dari halaman mana pun.
    return ChangeNotifierProvider(
      create: (_) => ChatViewModel(),
      child: MaterialApp(
        title: "Qur'an RAG",
        debugShowCheckedModeBanner: false,
        theme: AppTheme.app,
        initialRoute: '/',
        // Registrasi gerbang navigasi terstruktur (declarative route dictionary) aplikasi klien
        routes: {
          // AuthStateGate bertindak sebagai pengawal kondisi login (Auth persistence gatekeeper)
          '/': (context) => const AuthStateGate(),
          '/chat': (context) => const ChatView(),
          '/profile': (context) => const ProfileView(),
        },
      ),
    );
  }
}