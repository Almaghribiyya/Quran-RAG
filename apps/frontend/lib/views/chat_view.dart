/// Why: File ini merupakan layer rencana visual utama tempat interaksi obrolan RAG berlangsung.
/// Kegunaan & Manfaat: Menyediakan UI berlapis (AppBar sticky, Scrollable List, Floating Composer), menampilkan animasi mengetik (typing indicator), mengelola alur siklus dialog konfirmasi hapus, serta menangani snackbar error global.
/// 
/// Referensi & Dependensi:
/// - Flutter Provider/Consumer: https://pub.dev/packages/provider
library;

import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import 'package:firebase_auth/firebase_auth.dart';
import '../config/app_messages.dart';
import '../config/app_theme.dart';
import '../models/message_model.dart';
import '../services/app_intro_service.dart';
import '../services/auth_service.dart';
import '../viewmodels/chat_viewmodel.dart';
import 'widgets/chat/chat_app_bar.dart';
import 'widgets/chat/user_message_bubble.dart';
import 'widgets/chat/ai_message_bubble.dart';
import 'widgets/chat/chat_input_composer.dart';
import 'widgets/app_about_dialog.dart';
import 'widgets/sidebar_menu.dart';

// layar chat utama dengan tampilan percakapan ai.
// struktur: app bar (sticky) di atas, daftar pesan (scrollable) di tengah,
// input composer (mengambang) di bawah.
class ChatView extends StatefulWidget {
  const ChatView({super.key});

  @override
  State<ChatView> createState() => _ChatViewState();
}

class _ChatViewState extends State<ChatView> {
  // Kunci global scaffold untuk memanipulasi pemanggilan drawer eksternal dari sub-widget
  final _scaffoldKey = GlobalKey<ScaffoldState>();
  final AppIntroService _appIntroService = AppIntroService();
  // Flag memori siklus hidup widget untuk menjamin evaluasi onboarding dialog hanya dilakukan sekali
  bool _hasCheckedIntro = false;

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    if (_hasCheckedIntro) return;
    _hasCheckedIntro = true;
    // Penjadwalan pemanggilan dialog setelah frame UI selesai dipasang secara kokoh (frame safety call)
    WidgetsBinding.instance.addPostFrameCallback((_) {
      _showIntroIfNeeded();
    });
  }

  // Memeriksa kelayakan penayangan dialog instruksi onboarding aplikasi secara asinkronus.
  // Tujuan: Memastikan pengguna baru menerima panduan edukatif awal, serta langsung mengunci status intro agar tidak muncul kembali.
  Future<void> _showIntroIfNeeded() async {
    final user = FirebaseAuth.instance.currentUser;
    if (user == null || !mounted) return;
    final shouldShow = await _appIntroService.shouldShowIntro(user.uid);
    if (!shouldShow || !mounted) return;

    await AppAboutDialog.show(context, isFirstLogin: true);
    await _appIntroService.markIntroAsSeen(user.uid);
  }

  @override
  Widget build(BuildContext context) {
    final user = FirebaseAuth.instance.currentUser;
    return Scaffold(
      key: _scaffoldKey,
      drawer: const SidebarMenu(),
      body: Column(
        children: [
          // Komponen aplikasi bar statis di bagian atas layar
          ChatAppBar(
            onMenuPressed: () => _scaffoldKey.currentState?.openDrawer(),
            onProfilePressed: () => Navigator.pushNamed(context, '/profile'),
            profileImageUrl: user?.photoURL,
          ),
          // Layer dinamis area penayangan timeline pesan dan form input
          Expanded(
            child: Stack(
              children: [
                // Mengonsumsi mutasi state perubahan pesan RAG secara reaktif (Reactive UI consumer)
                Consumer<ChatViewModel>(
                  builder: (context, vm, _) {
                    // Blok pemantauan sinyal kesalahan (error tracking listener) dari layer bisnis
                    if (vm.lastError != null) {
                      WidgetsBinding.instance.addPostFrameCallback((_) {
                        if (!context.mounted) return;
                        final error = vm.lastError;
                        final needsReLogin = vm.requiresReLogin;
                        // Segera amankan state error agar tidak memicu luapan snackbar berulang (idempotent clear)
                        vm.clearError();

                        ScaffoldMessenger.of(context).showSnackBar(
                          SnackBar(
                            content: Text(
                              error ?? AppMessages.genericShortError,
                            ),
                            backgroundColor: Colors.red[700],
                            behavior: SnackBarBehavior.floating,
                            duration: const Duration(seconds: 4),
                            action: needsReLogin
                                ? SnackBarAction(
                                    label: AppMessages.reloginAction,
                                    textColor: Colors.white,
                                    onPressed: () async {
                                      await _handleReLogin(context);
                                    },
                                  )
                                : null,
                          ),
                        );
                      });
                    }

                    final messages = vm.currentChat;
                    return ListView.builder(
                      controller: vm.scrollController,
                      keyboardDismissBehavior:
                          ScrollViewKeyboardDismissBehavior.onDrag,
                      padding: const EdgeInsets.only(
                        left: 16,
                        right: 16,
                        top: 8,
                        bottom: 140, // Ruang kosong bawah (bottom safety padding) agar teks tidak terhalang input composer
                      ),
                      physics: const BouncingScrollPhysics(
                        parent: AlwaysScrollableScrollPhysics(),
                      ),
                      // Jumlah item list ditambah satu slot fungsional jika model sedang melakukan komputasi generasi teks (loading indicator slot)
                      itemCount: messages.length + (vm.isLoading ? 1 : 0),
                      itemBuilder: (context, index) {
                        if (index == messages.length) {
                          return _buildTypingIndicator(context);
                        }
                        final msg = messages[index];
                        
                        // Percabangan pembangun bubble chat berdasarkan entitas pengirim (Sender Layout Resolution)
                        if (msg.sender == MessageSender.user) {
                          // hanya pesan user terakhir yang bisa diedit
                          // (seperti ChatGPT/Gemini mobile)
                          final isLast = _isLastUserMessage(messages, index);
                          return UserMessageBubble(
                            text: msg.text,
                            timestamp: msg.timestamp,
                            avatarUrl: user?.photoURL,
                            isLastUserMessage: isLast,
                            onEdit: (isLast && !vm.isLoading)
                                ? () => vm.editUserMessage(index)
                                : null,
                            onDelete: vm.isLoading
                                ? null
                                : () => _confirmDeleteMessage(
                                      context,
                                      vm: vm,
                                      messageIndex: index,
                                      isUserMessage: true,
                                    ),
                          );
                        }
                        
                        // Evaluasi penentuan posisi guna memasang tombol aksi regenerasi pada respons AI paling akhir
                        final isLastAi = _isLastAiMessage(messages, index);
                        return AiMessageBubble(
                          message: msg,
                          isLastAiMessage: isLastAi,
                          onRegenerate: (isLastAi && !vm.isLoading)
                              ? () => vm.regenerateLastResponse()
                              : null,
                          onDelete: vm.isLoading
                              ? null
                              : () => _confirmDeleteMessage(
                                    context,
                                    vm: vm,
                                    messageIndex: index,
                                    isUserMessage: false,
                                  ),
                        );
                      },
                    );
                  },
                ),
                // Komponen input teks diletakkan mengambang di atas tumpukan terbawah stack layar
                const Positioned(
                  left: 0,
                  right: 0,
                  bottom: 0,
                  child: ChatInputComposer(),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  // Mengeksekusi pembersihan paksa seluruh sesi dan mengembalikan user ke halaman otentikasi awal.
  // Tujuan: Penanganan interupsi keamanan (force session termination) ketika token kedaluwarsa (401 unauthorized).
  Future<void> _handleReLogin(BuildContext context) async {
    final vm = context.read<ChatViewModel>();
    await AuthService().signOut();
    vm.clearAllSessions();

    if (!context.mounted) return;
    Navigator.pushNamedAndRemoveUntil(context, '/', (route) => false);
  }

  // Membuka dialog persetujuan sebelum menghapus data chat dari linimasa.
  // Tujuan: Menyediakan gerbang konfirmasi dua arah (two-step confirmation workflow) untuk mengamankan data pengguna dari ketidaksengajaan klik.
  Future<void> _confirmDeleteMessage(
    BuildContext context, {
    required ChatViewModel vm,
    required int messageIndex,
    required bool isUserMessage,
  }) async {
    final title = isUserMessage
        ? AppMessages.deletePromptTitle
        : AppMessages.deleteAiAnswerTitle;
    final content = isUserMessage
        ? AppMessages.deletePromptContent
        : AppMessages.deleteAiAnswerContent;
        
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (dialogContext) {
        return AlertDialog(
          title: Text(title),
          content: Text(content),
          actions: [
            TextButton(
              onPressed: () => Navigator.pop(dialogContext, false),
              child: const Text(AppMessages.actionCancel),
            ),
            TextButton(
              onPressed: () => Navigator.pop(dialogContext, true),
              child: const Text(AppMessages.actionDelete),
            ),
          ],
        );
      },
    );

    if (confirmed == true) {
      vm.deleteMessage(messageIndex);
    }
  }

  // Memindai mundur dari akhir indeks untuk menguji validitas pesan pengguna paling ujung.
  bool _isLastUserMessage(List<MessageModel> messages, int index) {
    for (int i = messages.length - 1; i >= 0; i--) {
      if (messages[i].sender == MessageSender.user) {
        return i == index;
      }
    }
    return false;
  }

  // Memindai mundur untuk mengonfirmasi posisi objek pesan kecerdasan buatan paling mutakhir.
  bool _isLastAiMessage(List<MessageModel> messages, int index) {
    for (int i = messages.length - 1; i >= 0; i--) {
      if (messages[i].sender == MessageSender.ai) {
        return i == index;
      }
    }
    return false;
  }

  // Mengonstruksi widget baris penanda proses komputasi generasi teks (shimmer/typing effect decoration).
  static Widget _buildTypingIndicator(BuildContext context) {
    final isDark = Theme.of(context).brightness == Brightness.dark;
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 12),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          // Struktur penampung dekorasi avatar AI
          Container(
            width: 32,
            height: 32,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              color: AppColors.primary.withValues(alpha: 0.20),
            ),
            child: const Icon(
              Icons.auto_awesome,
              size: 20,
              color: AppColors.primary,
            ),
          ),
          const SizedBox(width: 12),
          // Balon penampung komponen animasi titik bergerak
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 16),
            decoration: BoxDecoration(
              color: isDark
                  ? AppColors.bubbleAi
                  : AppColors.primary.withValues(alpha: 0.10),
              borderRadius: const BorderRadius.only(
                topLeft: Radius.circular(4),
                topRight: Radius.circular(16),
                bottomLeft: Radius.circular(16),
                bottomRight: Radius.circular(16),
              ),
            ),
            child: const _TypingDots(),
          ),
        ],
      ),
    );
  }
}

class _TypingDots extends StatefulWidget {
  const _TypingDots();

  @override
  State<_TypingDots> createState() => _TypingDotsState();
}

class _TypingDotsState extends State<_TypingDots>
    with SingleTickerProviderStateMixin {
  late final AnimationController _ctrl;

  @override
  void initState() {
    super.initState();
    // Instansiasi mesin pengatur linimasa durasi animasi berulang (looping animation controller)
    _ctrl = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 1200),
    )..repeat();
  }

  @override
  void dispose() {
    _ctrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return AnimatedBuilder(
      animation: _ctrl,
      builder: (context, _) {
        return Row(
          mainAxisSize: MainAxisSize.min,
          children: List.generate(3, (i) {
            // Perhitungan pergeseran waktu gelombang (wave animation delay factor) antar-titik lingkaran
            final delay = i * 0.2;
            final t = (_ctrl.value - delay).clamp(0.0, 1.0);
            final opacity = 0.3 + 0.7 * (1 - (2 * t - 1).abs());
            
            return Padding(
              padding: EdgeInsets.only(right: i < 2 ? 4 : 0),
              child: Opacity(
                opacity: opacity,
                child: Container(
                  width: 8,
                  height: 8,
                  decoration: const BoxDecoration(
                    shape: BoxShape.circle,
                    color: AppColors.primary,
                  ),
                ),
              ),
            );
          }),
        );
      },
    );
  }
}