/// Why: AuthService menjadi boundary tunggal autentikasi agar UI/ViewModel tidak berinteraksi langsung dengan SDK Firebase/Google.
/// Kegunaan & Manfaat: Menyediakan antarmuka terpadu untuk operasi pendaftaran email, masuk akun (email & Google Sign-In), pengayaan data profil pengguna secara otomatis, serta pembersihan sesi token saat keluar (sign-out).
/// 
/// Referensi & Dependensi:
/// - Firebase Auth Manual Sign-In: https://firebase.google.com/docs/auth/flutter/password-auth
/// - Google Sign-In Flutter Integration: https://pub.dev/packages/google_sign_in
library;

import 'dart:async';

import 'package:firebase_auth/firebase_auth.dart';
import 'package:google_sign_in/google_sign_in.dart';

import '../config/app_messages.dart';

// WHY: AuthService menjadi boundary tunggal autentikasi agar UI/ViewModel
// tidak berinteraksi langsung dengan SDK Firebase/Google.
class AuthService {
  // Konstanta konfigurasi durasi timeout global untuk mengamankan siklus request jaringan autentikasi
  static const Duration _authTimeout = Duration(seconds: 20);
  
  // Cakupan data hak akses Google API (OAuth Scopes) yang diajukan ke consent screen pengguna
  static const List<String> _googleScopes = <String>[
    'email',
    'https://www.googleapis.com/auth/userinfo.profile',
    'openid',
  ];
  
  // Instansiasi tunggal (Singleton pattern) GoogleSignIn untuk menghemat overhead inisialisasi native SDK
  static final GoogleSignIn _googleSignIn = GoogleSignIn.instance;
  static Future<void>? _googleInitialization;

  final FirebaseAuth _auth = FirebaseAuth.instance;

  // Menjamin kesiapan fungsi modul internal plugin Google Sign-In (Safe Init Guard).
  // Tujuan: Memanfaatkan mekanisme memoization agar proses inisialisasi native SDK hanya dieksekusi sekali di sepanjang daur hidup aplikasi.
  Future<void> _ensureGoogleInitialized() {
    return _googleInitialization ??= _googleSignIn.initialize();
  }

  // WHY: Register dipisah dari login agar error mapping UI lebih eksplisit.
  Future<UserCredential?> signUpWithEmail(String email, String password) async {
    try {
      return await _auth.createUserWithEmailAndPassword(
        email: email, 
        password: password
      ).timeout(_authTimeout);
    } catch (e) {
      rethrow;
    }
  }

  // WHY: Return credential mentah memberi fleksibilitas caller untuk alur lanjut.
  Future<UserCredential?> signInWithEmail(String email, String password) async {
    try {
      return await _auth.signInWithEmailAndPassword(
        email: email, 
        password: password
      ).timeout(_authTimeout);
    } catch (e) {
      rethrow;
    }
  }

  // WHY: Google flow mengurangi friction onboarding dibanding form password.
  Future<UserCredential?> signInWithGoogle() async {
    try {
      // Tahap 1: Verifikasi inisialisasi native bridge
      await _ensureGoogleInitialized().timeout(_authTimeout);

      // Verifikasi ketersediaan kapabilitas otentikasi pada platform target (e.g., penanganan isu engine web)
      if (!_googleSignIn.supportsAuthenticate()) {
        throw UnsupportedError(AppMessages.googleSignInWebUnsupported);
      }

      // Memicu native consent/account picker.
      final GoogleSignInAccount googleUser =
          await _googleSignIn
              .authenticate(scopeHint: _googleScopes)
              .timeout(_authTimeout);

      // Ambil id token Google untuk ditukar menjadi credential Firebase.
      final GoogleSignInAuthentication googleAuth = googleUser.authentication;
      final idToken = googleAuth.idToken;
      if (idToken == null || idToken.isEmpty) {
        throw StateError(AppMessages.googleSignInFailed);
      }

      // Tukar token Google menjadi credential Firebase.
      final AuthCredential credential = GoogleAuthProvider.credential(
        idToken: idToken,
      );

      // Final step: sign-in ke Firebase menggunakan credential terverifikasi.
      final userCredential =
          await _auth.signInWithCredential(credential).timeout(_authTimeout);

      // Sinkronisasi otomatis data profil publik bawaan Google (nama & avatar) ke identitas objek pengguna Firebase
      final user = userCredential.user;
      if (user != null) {
        final nextDisplayName =
            (googleUser.displayName ?? '').trim().isNotEmpty
                ? googleUser.displayName!.trim()
                : null;
        final nextPhotoUrl =
            (googleUser.photoUrl ?? '').trim().isNotEmpty
                ? googleUser.photoUrl!.trim()
                : null;

        // Hanya trigger update asinkronus ke server Firebase jika data lokal berbeda dengan server (Network mitigation saving)
        if (nextDisplayName != null && user.displayName != nextDisplayName) {
          await user.updateDisplayName(nextDisplayName);
        }
        if (nextPhotoUrl != null && user.photoURL != nextPhotoUrl) {
          await user.updatePhotoURL(nextPhotoUrl);
        }
        // Merefresh instance pengguna lokal agar perolehan perubahan metadata sinkron secara instan
        await user.reload();
      }

      return userCredential;
    } catch (e) {
      rethrow;
    }
  }

  // WHY: Sign-out dilakukan pada dua provider untuk mencegah auto-login tak sengaja.
  Future<void> signOut() async {
    try {
      // Sektor 1: Pembersihan token OAuth dan pemutusan sambungan akun Google Sign-In internal
      await _ensureGoogleInitialized().timeout(_authTimeout);
      await _googleSignIn.signOut().timeout(_authTimeout);
    } catch (_) {
      // Kegagalan pelepasan token Google diredam secara aman agar eksekusi sign-out utama Firebase tetap berjalan
    }
    // Sektor 2: Terminasi total sesi persistence state lokal pengguna pada Firebase Auth
    await _auth.signOut();
  }
}