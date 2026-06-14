/// Why: File ini mengelola persistensi lokal untuk melacak status penayangan halaman pengenalan/panduan aplikasi (App Intro/Onboarding).
/// Kegunaan & Manfaat: Mencegah gangguan UX (User Experience) dengan memastikan halaman intro hanya muncul satu kali per ID pengguna (uid) saat pertama kali masuk ke aplikasi, menggunakan penyimpanan key-value lokal yang ringan.
/// 
/// Referensi & Dependensi:
/// - SharedPreferences Flutter Package: https://pub.dev/packages/shared_preferences
library;

import 'package:shared_preferences/shared_preferences.dart';

class AppIntroService {
  // Versi penanda intro aktif untuk memfasilitasi reset otomatis jika di masa depan ada perubahan desain intro besar-besaran.
  static const String _introVersion = 'v1';

  // Membangun format string kunci pencarian unik unik berbasis kombinasi versi intro dan ID spesifik pengguna.
  // Tujuan: Mendukung fitur multi-user pada satu perangkat (device sharing) tanpa mencampuradukkan status intro antar-akun.
  String _keyForUser(String uid) => 'app_intro_seen_${_introVersion}_$uid';

  // Memeriksa status apakah halaman pengenalan perlu ditampilkan atau dilewati untuk pengguna tertentu.
  // Tujuan: Digunakan oleh widget splash/auth gate sebagai indikator penentu rute navigasi berikutnya secara asinkronus.
  Future<bool> shouldShowIntro(String uid) async {
    final prefs = await SharedPreferences.getInstance();
    return !(prefs.getBool(_keyForUser(uid)) ?? false);
  }

  // Menyimpan flag status ke dalam penyimpanan lokal yang menandakan pengguna telah melewati halaman intro.
  // Tujuan: Mengunci status penayangan intro secara permanen di tingkat disk lokal perangkat (disk persistence lock).
  Future<void> markIntroAsSeen(String uid) async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.setBool(_keyForUser(uid), true);
  }
}