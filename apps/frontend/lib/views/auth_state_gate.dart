/// Why: File ini merupakan gerbang reaktif (reactive authentication gate) untuk menentukan state routing awal pengguna.
/// Kegunaan & Manfaat: Menyaring status autentikasi Firebase secara real-time, mengotomatisasi pemuatan awal (pre-fetching) data sesi chat jika terautentikasi, serta menampilkan loading view transisi yang mulus guna mencegah kedipan UI (UI flashing).
/// 
/// References & Dependencies:
/// - Firebase Auth Stream: https://firebase.google.com/docs/auth/flutter/manage-users
/// - Flutter StreamBuilder & FutureBuilder Patterns
library;

import 'dart:async';

import 'package:firebase_auth/firebase_auth.dart';
import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../config/app_theme.dart';
import '../viewmodels/chat_viewmodel.dart';
import 'chat_view.dart';
import 'welcome_view.dart';

class AuthStateGate extends StatefulWidget {
  const AuthStateGate({super.key});

  @override
  State<AuthStateGate> createState() => _AuthStateGateState();
}

class _AuthStateGateState extends State<AuthStateGate> {
  // Melacak ID pengguna aktif untuk mendeteksi pergantian akun secara real-time
  String? _activeUid;
  // Menyimpan referensi masa depan asinkronus (Future) untuk proses pramuat dokumen sesi
  Future<void>? _loadSessionsFuture;

  // Menjamin proses penarikan data sesi dari Firestore hanya berjalan satu kali per daur hidup login user.
  // Tujuan: Mencegah redundansi pemanggilan fungsi I/O database (duplicate network fetch protection) ketika widget melakukan re-build.
  void _ensureSessionsLoaded(String uid) {
    if (_activeUid == uid && _loadSessionsFuture != null) return;
    _activeUid = uid;
    _loadSessionsFuture = context
        .read<ChatViewModel>()
        .loadUserSessions(uid)
        .timeout(const Duration(seconds: 15))
        .catchError((_) {});
  }

  @override
  Widget build(BuildContext context) {
    // Memantau perubahan status token dan sesi login pengguna secara reaktif via Stream
    return StreamBuilder<User?>(
      stream: FirebaseAuth.instance.idTokenChanges(),
      builder: (context, snapshot) {
        // Penanganan kondisi koneksi stream ketika baru pertama kali melakukan handshake data
        if (snapshot.connectionState == ConnectionState.waiting) {
          return const _AuthLoadingView();
        }

        final user = snapshot.data;
        // Kondisi jika pengguna tidak terautentikasi (tamu/belum login)
        if (user == null) {
          _activeUid = null;
          _loadSessionsFuture = null;
          return const WelcomeView();
        }

        // Pemicuan asinkronus pemuatan data sesi sebelum layer UI chat dipasang penuh
        _ensureSessionsLoaded(user.uid);

        // Sinkronisasi sinkronisitas tampilan UI dengan penyelesaian proses pemuatan sesi data user
        return FutureBuilder<void>(
          future: _loadSessionsFuture,
          builder: (context, sessionSnapshot) {
            if (sessionSnapshot.connectionState == ConnectionState.waiting) {
              return const _AuthLoadingView();
            }
            return const ChatView();
          },
        );
      },
    );
  }
}

class _AuthLoadingView extends StatelessWidget {
  const _AuthLoadingView();

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: AppColors.backgroundDark,
      body: const Center(
        child: CircularProgressIndicator(
          color: AppColors.primary,
          strokeWidth: 3,
        ),
      ),
    );
  }
}