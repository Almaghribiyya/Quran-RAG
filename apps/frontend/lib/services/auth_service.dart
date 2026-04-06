import 'dart:async';

import 'package:firebase_auth/firebase_auth.dart';
import 'package:google_sign_in/google_sign_in.dart';

// WHY: AuthService menjadi boundary tunggal autentikasi agar UI/ViewModel
// tidak berinteraksi langsung dengan SDK Firebase/Google.
class AuthService {
  static const Duration _authTimeout = Duration(seconds: 20);

  final FirebaseAuth _auth = FirebaseAuth.instance;
  final GoogleSignIn _googleSignIn = GoogleSignIn(
    scopes: [
      'email',
      'https://www.googleapis.com/auth/userinfo.profile',
      'openid',
    ],
  );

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
      // Memicu native consent/account picker.
      final GoogleSignInAccount? googleUser =
          await _googleSignIn.signIn().timeout(_authTimeout);

      // WHY: Null berarti user cancel; caller bisa tetap di layar login.
      if (googleUser == null) return null;

      // Ambil access token + id token dari Google.
      final GoogleSignInAuthentication googleAuth = 
          await googleUser.authentication.timeout(_authTimeout);

      // Tukar token Google menjadi credential Firebase.
      final AuthCredential credential = GoogleAuthProvider.credential(
        accessToken: googleAuth.accessToken,
        idToken: googleAuth.idToken,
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
    await _googleSignIn.signOut();
    await _auth.signOut();
  }
}