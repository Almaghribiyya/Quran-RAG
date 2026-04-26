import 'package:shared_preferences/shared_preferences.dart';

class AppIntroService {
  static const String _introVersion = 'v1';

  String _keyForUser(String uid) => 'app_intro_seen_${_introVersion}_$uid';

  Future<bool> shouldShowIntro(String uid) async {
    final prefs = await SharedPreferences.getInstance();
    return !(prefs.getBool(_keyForUser(uid)) ?? false);
  }

  Future<void> markIntroAsSeen(String uid) async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.setBool(_keyForUser(uid), true);
  }
}
