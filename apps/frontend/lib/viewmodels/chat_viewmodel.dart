/// Why: ViewModel ini memegang state utama untuk layar percakapan (Chat View).
/// Kegunaan & Manfaat: Memisahkan logika bisnis (pengelolaan multi-sesi, budget karakter/token, retry, regenerasi jawaban) dari kode UI (Widget), mengikuti arsitektur MVVM.
/// 
/// Referensi & Dependensi:
/// - Flutter Provider/ChangeNotifier: https://flutter.dev/docs/development/data-and-backend/state-mgmt/simple

import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;
import '../config/api_config.dart';
import '../models/message_model.dart';
import '../services/nlp_service.dart';
import '../services/firestore_service.dart';

// WHY: Satu source-of-truth state chat agar View tetap deklaratif.
// ViewModel ini mengorkestrasi multi-sesi, kirim pesan, cancellation,
// serta sinkronisasi Firestore tanpa membebani layer widget.
class ChatViewModel extends ChangeNotifier {
  static const String _sessionBudgetExceededMessage =
      'Sesi obrolan ini sudah mencapai batas kapasitas agar percakapan tetap stabil. '
      'Silakan lanjutkan dengan membuat sesi obrolan baru.';

  final TextEditingController textController = TextEditingController();
  final ScrollController scrollController = ScrollController();
  final NlpService _nlpService;
  final FirestoreService _firestoreService;

  List<ChatSession> sessions = [];
  String? activeSessionId;
  bool isLoading = false;

  // WHY: UI membaca `lastError` sekali lalu memanggil `clearError()`.
  String? lastError;

  // WHY: 401 perlu CTA khusus "Login Ulang", bukan snackbar generik.
  bool requiresReLogin = false;

  // WHY: Menyamakan UX dengan ChatGPT/Gemini untuk edit prompt terakhir.
  bool isEditingMessage = false;

  // WARNING: Hanya satu request aktif per ViewModel; membuat request paralel
  // akan menimpa referensi client ini dan mempersulit stop/cancel.
  http.Client? _activeClient;
  bool _stopRequested = false;

  String? _currentUid;

  List<MessageModel> get currentChat {
    if (activeSessionId == null) return [];
    final idx = sessions.indexWhere((s) => s.id == activeSessionId);
    if (idx == -1) return [];
    return sessions[idx].messages;
  }

  ChatViewModel({NlpService? nlpService, FirestoreService? firestoreService})
    : _nlpService = nlpService ?? NlpService(),
      _firestoreService = firestoreService ?? FirestoreService() {
    createNewSession();
  }

  // WHY: Login/logout tidak boleh selalu menambah sesi kosong baru.
  // Prioritaskan sesi yang belum dipakai, lalu fallback ke sesi terbaru.
  String? _preferredSessionId(List<ChatSession> availableSessions) {
    if (availableSessions.isEmpty) return null;

    for (final session in availableSessions) {
      if (session.messages.isEmpty) {
        return session.id;
      }
    }

    return availableSessions.first.id;
  }

  // WHY: Mencegah snackbar duplikat saat widget rebuild.
  void clearError() {
    if (lastError != null || requiresReLogin) {
      lastError = null;
      requiresReLogin = false;
      notifyListeners();
    }
  }

  // WHY: Firestore adalah source persistence lintas device/login.
  // Jika user belum punya sesi, pertahankan sesi lokal awal sebagai seed.
  Future<void> loadUserSessions(String uid) async {
    _currentUid = uid;
    try {
      final loaded = await _firestoreService.loadChatSessions(uid);
      if (loaded.isNotEmpty) {
        sessions = loaded;
        activeSessionId = _preferredSessionId(loaded);
      } else {
        if (sessions.isEmpty) {
          final newSession = ChatSession(
            id: DateTime.now().millisecondsSinceEpoch.toString(),
            title: "Obrolan Baru",
            messages: [],
            createdAt: DateTime.now(),
          );
          sessions = [newSession];
          activeSessionId = newSession.id;
          await _firestoreService.saveChatSession(uid, newSession);
        } else {
          activeSessionId = _preferredSessionId(sessions);
          await _firestoreService.saveChatSession(uid, sessions.first);
        }
      }
    } catch (e) {
      debugPrint('Gagal memuat sesi obrolan: $e');
    }
    notifyListeners();
  }

  void createNewSession() {
    if (isEditingMessage) cancelEditMode();
    final newSession = ChatSession(
      id: DateTime.now().millisecondsSinceEpoch.toString(),
      title: "Obrolan Baru",
      messages: [],
      createdAt: DateTime.now(),
    );
    sessions.insert(0, newSession);
    activeSessionId = newSession.id;
    notifyListeners();
    _saveSessionToFirestore(newSession);
  }

  void switchSession(String sessionId) {
    if (isEditingMessage) cancelEditMode();
    activeSessionId = sessionId;
    notifyListeners();
    _scrollToBottom();
  }

  void renameSession(String sessionId, String newTitle) {
    final sessionIndex = sessions.indexWhere((s) => s.id == sessionId);
    if (sessionIndex != -1 && newTitle.isNotEmpty) {
      sessions[sessionIndex].title = newTitle;
      notifyListeners();
      _saveSessionToFirestore(sessions[sessionIndex]);
    }
  }

  void deleteSession(String sessionId) {
    if (isEditingMessage) cancelEditMode();
    sessions.removeWhere((s) => s.id == sessionId);
    _deleteSessionFromFirestore(sessionId);
    if (sessions.isEmpty) {
      createNewSession();
    } else if (activeSessionId == sessionId) {
      activeSessionId = sessions.first.id;
    }
    notifyListeners();
  }

  void clearAllSessions() {
    sessions.clear();
    activeSessionId = null;
    _currentUid = null;
    textController.clear();
    isEditingMessage = false;
    _editingAtIndex = null;
    pendingDeleteSessionId = null;
    lastError = null;
    requiresReLogin = false;
    notifyListeners();
  }

  // WHY: Selaraskan history yang dikirim dengan batas backend terbaru.
  // Backend hanya memproses 8 pesan riwayat terakhir dan memangkas konteks
  // berdasarkan budget karakter internalnya.
  static const int _maxHistoryMessages = 8;
  static const double _charsPerTokenEstimate = 4.0;

  /// Menghitung estimasi karakter. Tujuan: Memeriksa budget sesi.
  int _estimateSessionChars(
    Iterable<MessageModel> messages, {
    String incomingText = '',
    bool includeIncomingText = true,
  }) {
    int total = includeIncomingText ? incomingText.trim().length : 0;
    for (final message in messages) {
      final text = message.text.trim();
      if (text.isEmpty) continue;
      total += text.length;
      final followUp = message.followUp.trim();
      if (followUp.isNotEmpty) {
        total += followUp.length;
      }
    }
    return total;
  }

  /// Menghitung estimasi token. Tujuan: Mencegah user mengirim request melebihi limit LLM backend.
  int _estimateSessionTokens(
    Iterable<MessageModel> messages, {
    String incomingText = '',
    bool includeIncomingText = true,
  }) {
    final totalChars = _estimateSessionChars(
      messages,
      incomingText: incomingText,
      includeIncomingText: includeIncomingText,
    );
    return (totalChars / _charsPerTokenEstimate).ceil();
  }

  // WHY: Menandai titik truncation saat user men-submit hasil edit.
  int? _editingAtIndex;

  // WHY: Model edit "lazy delete" menjaga data aman saat user batal edit.
  // Pesan lama baru dipangkas ketika user benar-benar mengirim ulang.
  void editUserMessage(int messageIndex) {
    if (activeSessionId == null || isLoading) return;
    final sessionIndex = sessions.indexWhere((s) => s.id == activeSessionId);
    if (sessionIndex == -1) return;

    final messages = sessions[sessionIndex].messages;
    if (messageIndex < 0 || messageIndex >= messages.length) return;
    if (messages[messageIndex].sender != MessageSender.user) return;

    final editText = messages[messageIndex].text;

    // WHY: Menunda penghapusan mencegah kehilangan konteks saat cancel.
    _editingAtIndex = messageIndex;

    // WHY: Cursor dipindah ke akhir agar siap lanjut mengetik.
    textController.text = editText;
    textController.selection = TextSelection.fromPosition(
      TextPosition(offset: editText.length),
    );

    isEditingMessage = true;
    notifyListeners();
  }

  // WHY: Regenerate mempertahankan prompt user terakhir untuk variasi jawaban
  // tanpa menambah duplikasi pesan user di timeline.
  void regenerateLastResponse() {
    if (activeSessionId == null || isLoading) return;
    final sessionIndex = sessions.indexWhere((s) => s.id == activeSessionId);
    if (sessionIndex == -1) return;

    final messages = sessions[sessionIndex].messages;
    if (messages.isEmpty) return;

    if (messages.last.sender != MessageSender.ai) return;

    // WHY: Ambil prompt user yang memicu jawaban AI terakhir.
    String? lastUserText;
    for (int i = messages.length - 2; i >= 0; i--) {
      if (messages[i].sender == MessageSender.user) {
        lastUserText = messages[i].text;
        break;
      }
    }
    if (lastUserText == null) return;

    messages.removeLast();
    notifyListeners();

    textController.text = lastUserText;
    sendMessage(isRegenerate: true);
  }

  // WHY: Menjaga konsistensi pasangan user->ai di timeline chat.
  void deleteMessage(int messageIndex) {
    if (activeSessionId == null || isLoading) return;
    final sessionIndex = sessions.indexWhere((s) => s.id == activeSessionId);
    if (sessionIndex == -1) return;

    final messages = sessions[sessionIndex].messages;
    if (messageIndex < 0 || messageIndex >= messages.length) return;

    final msg = messages[messageIndex];
    if (msg.sender == MessageSender.user) {
      int endIdx = messageIndex + 1;
      if (endIdx < messages.length &&
          messages[endIdx].sender == MessageSender.ai) {
        endIdx++;
      }
      messages.removeRange(messageIndex, endIdx);
    } else {
      messages.removeAt(messageIndex);
    }

    notifyListeners();
    _saveSessionToFirestore(sessions[sessionIndex]);
  }

  // WHY: Delete dialog memakai two-step confirmation untuk cegah salah hapus.
  String? pendingDeleteSessionId;

  // WHY: View bertugas menampilkan dialog, ViewModel simpan intent.
  void requestDeleteSession(String sessionId) {
    pendingDeleteSessionId = sessionId;
    notifyListeners();
  }

  void confirmDeleteSession() {
    if (pendingDeleteSessionId != null) {
      deleteSession(pendingDeleteSessionId!);
      pendingDeleteSessionId = null;
    }
  }

  void cancelDeleteSession() {
    pendingDeleteSessionId = null;
    notifyListeners();
  }

  // WHY: Dipanggil saat user pindah sesi atau menutup banner edit.
  void cancelEditMode() {
    isEditingMessage = false;
    _editingAtIndex = null;
    textController.clear();
    notifyListeners();
  }

  // WHY: Meniru UX modern chat AI; user bisa membatalkan generasi panjang.
  // WARNING: Jangan reuse `_activeClient` setelah `close()`, buat instance baru.
  void stopResponse() {
    if (!isLoading || _activeClient == null) return;
    _stopRequested = true;
    _activeClient!.close();
    _activeClient = null;
    // State final (`isLoading=false`) diselesaikan di `finally` sendMessage.
  }

  /// Menjalankan lifecycle utama pengiriman pesan. Tujuan: Orkestrasi request, validasi budget, dan update state.
  void sendMessage({bool isRegenerate = false}) async {
    final text = textController.text.trim();
    if (text.isEmpty || activeSessionId == null) return;

    final targetSessionId = activeSessionId!;
    int sessionIndex = sessions.indexWhere((s) => s.id == targetSessionId);
    if (sessionIndex == -1) return;

    // WHY: Commit perubahan edit hanya saat submit, bukan saat masuk mode edit.
    if (_editingAtIndex != null) {
      final editIdx = _editingAtIndex!;
      final msgs = sessions[sessionIndex].messages;
      if (editIdx < msgs.length) {
        msgs.removeRange(editIdx, msgs.length);
      }
    }

    final projectedMessages = List<MessageModel>.from(sessions[sessionIndex].messages);
    final projectedSessionChars = _estimateSessionChars(
      projectedMessages,
      incomingText: text,
      includeIncomingText: !isRegenerate,
    );
    final projectedSessionTokens = _estimateSessionTokens(
      projectedMessages,
      incomingText: text,
      includeIncomingText: !isRegenerate,
    );
    if (projectedSessionChars > ApiConfig.sessionCharBudget ||
        projectedSessionTokens > ApiConfig.sessionTokenBudget) {
      lastError = _sessionBudgetExceededMessage;
      sessions[sessionIndex].messages.add(
        MessageModel(
          id: DateTime.now().toString(),
          text: _sessionBudgetExceededMessage,
          sender: MessageSender.ai,
          timestamp: DateTime.now(),
        ),
      );
      notifyListeners();
      _scrollToBottom();
      return;
    }

    // WHY: Judul sesi diambil dari prompt pertama untuk memudahkan scan drawer.
    if (sessions[sessionIndex].messages.isEmpty) {
      sessions[sessionIndex].title = text.length > 25
          ? "${text.substring(0, 25)}..."
          : text;
    }

    // WHY: Hindari duplikasi pesan user saat aksi regenerate.
    if (!isRegenerate) {
      sessions[sessionIndex].messages.add(
        MessageModel(
          id: DateTime.now().toString(),
          text: text,
          sender: MessageSender.user,
          timestamp: DateTime.now(),
        ),
      );
    }

    textController.clear();
    isLoading = true;
    isEditingMessage = false;
    _editingAtIndex = null;
    lastError = null;
    requiresReLogin = false;
    notifyListeners();
    _scrollToBottom();

    // WHY: Isolasi lifecycle per request agar stop hanya mengenai request aktif.
    _stopRequested = false;
    _activeClient = http.Client();

    // WHY: History harus mengecualikan prompt yang baru dikirim agar backend
    // tidak menerima duplikasi konteks pada giliran yang sama.
    List<Map<String, String>>? chatHistory;
    final allMessages = sessions[sessionIndex].messages;
    if (allMessages.length > 1) {
      final historyMessages = allMessages.sublist(
        (allMessages.length - 1 - _maxHistoryMessages).clamp(
          0,
          allMessages.length - 1,
        ),
        allMessages.length - 1,
      );
      if (historyMessages.isNotEmpty) {
        chatHistory = historyMessages
            .map(
              (m) => {
                'peran': m.sender == MessageSender.user ? 'user' : 'ai',
                'konten': [
                  m.text.trim(),
                  if (m.followUp.trim().isNotEmpty) m.followUp.trim(),
                ].where((segment) => segment.isNotEmpty).join('\n\n'),
              },
            )
            .toList();
      }
    }

    try {
      final response = await _nlpService.getAnswerFromVectorDB(
        text,
        client: _activeClient,
        chatHistory: chatHistory,
        sessionTotalChars: projectedSessionChars,
        sessionTotalTokens: projectedSessionTokens,
      );

      sessionIndex = sessions.indexWhere((s) => s.id == targetSessionId);
      if (sessionIndex == -1) return;

      List<VerseReference> refs = [];
      if (response['references'] != null) {
        refs = (response['references'] as List)
            .map((data) => VerseReference.fromJson(data))
            .toList();
      }

      final followUp = (response['follow_up'] ?? '').toString().trim();
      final answerText = (response['answer'] ?? '').toString().trim();

      sessions[sessionIndex].messages.add(
        MessageModel(
          id: DateTime.now().toString(),
          text: answerText,
          followUp: followUp,
          sender: MessageSender.ai,
          timestamp: DateTime.now(),
          verseReferences: refs,
        ),
      );
    } on NlpCancelledException {
      // WHY: Stop adalah aksi eksplisit user, bukan fault sistem.
      sessionIndex = sessions.indexWhere((s) => s.id == targetSessionId);
      if (sessionIndex == -1) return;
      lastError = null;

      sessions[sessionIndex].messages.add(
        MessageModel(
          id: DateTime.now().toString(),
          text: 'Response dihentikan.',
          sender: MessageSender.ai,
          timestamp: DateTime.now(),
        ),
      );
    } on NlpException catch (e) {
      // WHY: Error mapping dari service menjaga pesan konsisten lintas flow.
      sessionIndex = sessions.indexWhere((s) => s.id == targetSessionId);
      if (sessionIndex == -1) return;

      // WHY: Jika user sudah menekan Stop, prioritaskan status pembatalan.
      if (_stopRequested) {
        lastError = null;
        sessions[sessionIndex].messages.add(
          MessageModel(
            id: DateTime.now().toString(),
            text: 'Response dihentikan.',
            sender: MessageSender.ai,
            timestamp: DateTime.now(),
          ),
        );
        return;
      }

      // WHY: UI menampilkan tombol khusus login ulang ketika token invalid.
      if (e.statusCode == 401) {
        requiresReLogin = true;
        lastError = e.message;
      } else {
        lastError = e.message;
      }

      sessions[sessionIndex].messages.add(
        MessageModel(
          id: DateTime.now().toString(),
          text: e.message,
          sender: MessageSender.ai,
          timestamp: DateTime.now(),
        ),
      );
    } catch (e) {
      // WARNING: Jangan tampilkan exception mentah ke pengguna akhir.
      sessionIndex = sessions.indexWhere((s) => s.id == targetSessionId);
      if (sessionIndex == -1) return;

      // WHY: Menangani race-condition saat cancel menghasilkan exception generik.
      if (_stopRequested) {
        lastError = null;
        sessions[sessionIndex].messages.add(
          MessageModel(
            id: DateTime.now().toString(),
            text: 'Response dihentikan.',
            sender: MessageSender.ai,
            timestamp: DateTime.now(),
          ),
        );
        return;
      }

      String fallbackMsg =
          "Maaf, terjadi kesalahan yang tidak terduga. "
          "Silakan coba lagi.";

      // WHY: Deteksi error koneksi di luar NlpException (misal saat inisialisasi)
      final errStr = e.toString().toLowerCase();
      if (errStr.contains('timeoutexception') ||
          errStr.contains('server membutuhkan waktu terlalu lama')) {
        fallbackMsg =
            "Server membutuhkan waktu terlalu lama untuk merespons. Silakan coba lagi.";
      } else if (errStr.contains('socketexception') ||
          errStr.contains('connection failed') ||
          errStr.contains('host lookup failed') ||
          errStr.contains('handshakeException') ||
          errStr.contains('clientexception') ||
          errStr.contains('koneksi gagal')) {
        fallbackMsg = "Koneksi gagal. Periksa koneksi internet Anda.";
      } else if (errStr.contains('server mengalami gangguan') ||
          errStr.contains('internal server error') ||
          errStr.contains('bad gateway') ||
          errStr.contains('service unavailable')) {
        fallbackMsg = "Server mengalami gangguan. Silakan coba lagi nanti.";
      }

      lastError = fallbackMsg;

      sessions[sessionIndex].messages.add(
        MessageModel(
          id: DateTime.now().toString(),
          text: fallbackMsg,
          sender: MessageSender.ai,
          timestamp: DateTime.now(),
        ),
      );
    } finally {
      _activeClient = null;
      _stopRequested = false;
      isLoading = false;
      notifyListeners();
      _scrollToBottom();

      sessionIndex = sessions.indexWhere((s) => s.id == targetSessionId);
      if (sessionIndex != -1) {
        _saveSessionToFirestore(sessions[sessionIndex]);
      }
    }
  }

  // WHY: Persistensi dibuat non-blocking agar UI tetap responsif.
  // TODO: Tambahkan retry queue lokal jika butuh jaminan durability offline.
  void _saveSessionToFirestore(ChatSession session) {
    if (_currentUid == null) return;
    _firestoreService.saveChatSession(_currentUid!, session).catchError((e) {
      debugPrint('Gagal menyimpan sesi ke Firestore: $e');
    });
  }

  // WHY: Kegagalan hapus tidak boleh membuat app crash; cukup log warning.
  void _deleteSessionFromFirestore(String sessionId) {
    if (_currentUid == null) return;
    _firestoreService.deleteChatSession(_currentUid!, sessionId).catchError((
      e,
    ) {
      debugPrint('Gagal menghapus sesi dari Firestore: $e');
    });
  }

  void _scrollToBottom() {
    Future.delayed(const Duration(milliseconds: 100), () {
      if (scrollController.hasClients) {
        scrollController.animateTo(
          scrollController.position.maxScrollExtent,
          duration: const Duration(milliseconds: 300),
          curve: Curves.easeOut,
        );
      }
    });
  }

  @override
  void dispose() {
    _activeClient?.close();
    _activeClient = null;
    textController.dispose();
    scrollController.dispose();
    super.dispose();
  }
}
