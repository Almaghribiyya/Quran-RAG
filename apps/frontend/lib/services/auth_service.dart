import 'dart:async';

import 'package:firebase_auth/firebase_auth.dart';
import 'package:google_sign_in/google_sign_in.dart';

import '../config/app_messages.dart';

// WHY: AuthService menjadi boundary tunggal autentikasi agar UI/ViewModel
// tidak berinteraksi langsung dengan SDK Firebase/Google.
class AuthService {
  static const Duration _authTimeout = Duration(seconds: 20);
  static const List<String> _googleScopes = <String>[
    'email',
    'https://www.googleapis.com/auth/userinfo.profile',
    'openid',
  ];
  static final GoogleSignIn _googleSignIn = GoogleSignIn.instance;
  static Future<void>? _googleInitialization;

  final FirebaseAuth _auth = FirebaseAuth.instance;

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
      await _ensureGoogleInitialized().timeout(_authTimeout);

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

        if (nextDisplayName != null && user.displayName != nextDisplayName) {
          await user.updateDisplayName(nextDisplayName);
        }
        if (nextPhotoUrl != null && user.photoURL != nextPhotoUrl) {
          await user.updatePhotoURL(nextPhotoUrl);
        }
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
      await _ensureGoogleInitialized().timeout(_authTimeout);
      await _googleSignIn.signOut().timeout(_authTimeout);
    } catch (_) {}
    await _auth.signOut();
  }
}
