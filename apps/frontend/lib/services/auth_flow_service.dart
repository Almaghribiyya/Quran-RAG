/// Why: File ini mengelola alur orkestrasi sekuensial setelah pengguna berhasil melewati gerbang otentikasi (Post-Authentication Lifecycle Flow).
/// Kegunaan & Manfaat: Menjamin sinkronisasi profil user ke cloud database dan pemuatan prasyarat data sesi memori chat (pre-fetching data) diselesaikan secara tertib dengan batasan waktu (timeout protection) sebelum mengalihkan rute layar.
/// 
/// Referensi & Dependensi:
/// - Firebase Auth SDK Package: https://pub.dev/packages/firebase_auth
/// - Flutter Navigation Patterns: https://api.flutter.dev/flutter/widgets/Navigator-class.html
library;

import 'package:firebase_auth/firebase_auth.dart';
import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../viewmodels/chat_viewmodel.dart';
import 'firestore_service.dart';

class AuthFlowService {
  const AuthFlowService();

  // Menyinkronkan data profil pengguna aktif dari Firebase Auth ke dokumen Firestore.
  // Tujuan: Memastikan rekam data user (seperti display name, email, dan photo URL) selalu terbarui di layer database cloud dengan proteksi pembatalan otomatis jika koneksi tersendat.
  Future<void> syncUserProfile({
    required FirestoreService firestoreService,
    required Duration timeout,
  }) async {
    final user = FirebaseAuth.instance.currentUser;
    if (user == null) return;

    try {
      // Pembatasan runtime via metode .timeout agar proses tidak menggantung tanpa batas jika koneksi buruk (network hang mitigation)
      await firestoreService.saveUserProfile(user).timeout(timeout);
    } catch (_) {
      // Pengecualian sengaja diredam (silent bypass) agar kegagalan sinkronisasi profil sekunder tidak memblokir akses utama masuk ke aplikasi
    }
  }

  // Menginisialisasi pemuatan riwayat chat dan memindahkan rute navigasi ke halaman Chat View.
  // Tujuan: Melakukan pre-loading data sesi dari database lokal/cloud ke layer state management, dilanjutkan dengan pengalihan layar aman (context-mounted verified navigation).
  Future<void> navigateToChatIfAuthenticated({
    required BuildContext context,
    required Duration timeout,
    bool clearStack = true,
  }) async {
    final user = FirebaseAuth.instance.currentUser;
    // Pengecekan predikat mounted secara defensif untuk mencegah memory leak atau crash akibat manipulasi konteks widget tree yang sudah mati
    if (user == null || !context.mounted) return;

    try {
      // Membaca ViewModel secara pasif (tanpa re-build trigger) untuk memicu pemuatan riwayat obrolan masa lalu pengguna
      await context.read<ChatViewModel>().loadUserSessions(user.uid).timeout(
            timeout,
          );
    } catch (_) {
      // Fallback tetap mengizinkan pengguna masuk ke UI obrolan meskipun proses pramuat sesi mengalami kegagalan timeout
    }

    if (!context.mounted) return;
    
    // Mengeksekusi mutasi rute navigasi berdasarkan konfigurasi penghapusan tumpukan histori halaman (routing mode handler)
    if (clearStack) {
      // Membuang seluruh tumpukan halaman masa lalu (e.g., login/splash) agar user tidak bisa menekan tombol back fisik untuk kembali ke gerbang login
      Navigator.pushNamedAndRemoveUntil(context, '/chat', (route) => false);
    } else {
      Navigator.pushReplacementNamed(context, '/chat');
    }
  }

  // Titik komando utama (facade orkestrator) yang menyatukan seluruh rangkaian sekuensial pasca-login secara atomik.
  // Tujuan: Menjamin eksekusi berurutan berjalan presisi, dimulai dari penyimpanan profil, disusul dengan pre-fetching data sesi, dan diakhiri dengan pemindahan rute UI.
  Future<void> completePostAuthFlow({
    required BuildContext context,
    required FirestoreService firestoreService,
    required Duration timeout,
  }) async {
    // Tahap 1: Jalankan sinkronisasi entitas profil cloud
    await syncUserProfile(
      firestoreService: firestoreService,
      timeout: timeout,
    );
    
    if (!context.mounted) return;
    
    // Tahap 2: Jalankan penarikan state data internal dan pengalihan rute navigasi final
    await navigateToChatIfAuthenticated(
      context: context,
      timeout: timeout,
      clearStack: true,
    );
  }
}