import 'package:cloud_firestore/cloud_firestore.dart';
import 'package:firebase_auth/firebase_auth.dart';
import '../models/message_model.dart';

class FirestoreService {
  final FirebaseFirestore _db = FirebaseFirestore.instance;

  // WHY: Profil dipisah dari sesi chat agar query metadata user tetap ringan.
  Future<void> saveUserProfile(User user) async {
    final docRef = _db.collection('users').doc(user.uid);
    final doc = await docRef.get();

    if (doc.exists) {
      // WHY: Sinkronkan profil terbaru saat login ulang (nama/foto/email/provider).
      await docRef.update({
        'email': user.email ?? '',
        'displayName': user.displayName ?? '',
        'photoURL': user.photoURL ?? '',
        'provider': user.providerData.isNotEmpty
            ? user.providerData.first.providerId
            : 'unknown',
        'lastLogin': FieldValue.serverTimestamp(),
      });
    } else {
      // WHY: Simpan snapshot awal provider untuk audit sederhana.
      await docRef.set({
        'uid': user.uid,
        'email': user.email ?? '',
        'displayName': user.displayName ?? '',
        'photoURL': user.photoURL ?? '',
        'provider': user.providerData.isNotEmpty
            ? user.providerData.first.providerId
            : 'unknown',
        'createdAt': FieldValue.serverTimestamp(),
        'lastLogin': FieldValue.serverTimestamp(),
      });
    }
  }

  // WHY: Return null jika belum ada dokumen agar caller bisa fallback aman.
  Future<Map<String, dynamic>?> getUserProfile(String uid) async {
    final doc = await _db.collection('users').doc(uid).get();
    return doc.exists ? doc.data() : null;
  }

  // WHY: Path helper mencegah typo path koleksi di banyak method.
  CollectionReference<Map<String, dynamic>> _sessionsRef(String uid) =>
      _db.collection('users').doc(uid).collection('chat_sessions');

  // WARNING: Menyimpan `messages` sebagai array dalam satu dokumen sesi.
  // Pantau limit dokumen Firestore (1MB) bila percakapan sangat panjang.
  Future<void> saveChatSession(String uid, ChatSession session) async {
    await _sessionsRef(uid).doc(session.id).set(session.toJson());
  }

  // WHY: Urut terbaru dulu agar UX drawer langsung menampilkan sesi aktif terkini.
  Future<List<ChatSession>> loadChatSessions(String uid) async {
    final snapshot = await _sessionsRef(uid)
        .orderBy('createdAt', descending: true)
        .get();
    return snapshot.docs
        .map((doc) => ChatSession.fromJson(doc.data()))
        .toList();
  }

  // WHY: Delete langsung pada dokumen sesi; tidak menyentuh profil user.
  Future<void> deleteChatSession(String uid, String sessionId) async {
    await _sessionsRef(uid).doc(sessionId).delete();
  }
}
