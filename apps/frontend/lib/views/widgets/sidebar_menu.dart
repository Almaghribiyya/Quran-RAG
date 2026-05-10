import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import 'package:google_fonts/google_fonts.dart';
import '../../config/app_messages.dart';
import '../../config/app_theme.dart';
import '../../models/message_model.dart';
import '../../viewmodels/chat_viewmodel.dart';
import 'package:firebase_auth/firebase_auth.dart';
import '../../services/auth_service.dart';
import 'app_about_dialog.dart';
import 'drawer/drawer_user_profile.dart';
import 'drawer/drawer_header_new_chat.dart';
import 'drawer/chat_session_grouped_list.dart';
import 'drawer/drawer_footer_navigation.dart';

// drawer navigasi riwayat chat, terintegrasi dengan ChatViewModel via Provider
class SidebarMenu extends StatefulWidget {
  const SidebarMenu({super.key});

  @override
  State<SidebarMenu> createState() => _SidebarMenuState();
}

class _SidebarMenuState extends State<SidebarMenu> {
  final TextEditingController _searchController = TextEditingController();
  String _searchQuery = '';

  @override
  void initState() {
    super.initState();
    _searchController.addListener(() {
      setState(() => _searchQuery = _searchController.text.trim().toLowerCase());
    });
  }

  @override
  void dispose() {
    _searchController.dispose();
    super.dispose();
  }

  String _searchableText(String text) {
    var value = text;

    value = value.replaceAllMapped(
      RegExp(r'\*\*Rujukan\s+ayat:\*\*[\s\S]*$', caseSensitive: false),
      (_) => '',
    );

    value = value
        .replaceAll('*', ' ')
        .replaceAll('`', ' ')
        .replaceAll('#', ' ')
        .replaceAll(RegExp(r'\s+'), ' ')
        .trim()
        .toLowerCase();

    return value;
  }

  // filter sesi berdasarkan judul atau isi pesan sesuai query pencarian
  List<ChatSession> _filterSessions(List<ChatSession> sessions) {
    if (_searchQuery.isEmpty) return sessions;
    return sessions.where((session) {
      // cocokkan judul sesi
      if (session.title.toLowerCase().contains(_searchQuery)) return true;
      // cocokkan isi pesan
      return session.messages.any(
        (msg) => _searchableText(msg.text).contains(_searchQuery),
      );
    }).toList();
  }

  @override
  Widget build(BuildContext context) {
    final isDark = Theme.of(context).brightness == Brightness.dark;

    return Drawer(
      backgroundColor: isDark ? AppColors.backgroundDark : AppColors.backgroundLight,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.only(
          topRight: Radius.circular(0),
          bottomRight: Radius.circular(0),
        ),
      ),
      child: Container(
        decoration: BoxDecoration(
          border: Border(
            right: BorderSide(
              color: isDark
                  ? Colors.white.withValues(alpha: 0.05)
                  : AppColors.slate200,
            ),
          ),
        ),
        child: SafeArea(
          child: Consumer<ChatViewModel>(
            builder: (context, viewModel, child) {
              final filteredSessions = _filterSessions(viewModel.sessions);

              return Column(
                children: [
                  // tombol chat baru
                  DrawerHeaderNewChat(
                    onPressed: () {
                      viewModel.createNewSession();
                      _searchController.clear();
                      Navigator.pop(context);
                    },
                  ),

                  // kolom pencarian
                  _buildSearchBar(isDark),

                  // daftar riwayat chat yang bisa di-scroll
                  Expanded(
                    child: Scrollbar(
                      thickness: 6,
                      radius: const Radius.circular(3),
                      thumbVisibility: false,
                      child: ChatSessionGroupedList(
                        sessions: filteredSessions,
                        activeSessionId: viewModel.activeSessionId,
                        onSessionSelected: (sessionId) {
                          viewModel.switchSession(sessionId);
                          _searchController.clear();
                          Navigator.pop(context);
                        },
                        onRenameSession: (sessionId) {
                          final session = viewModel.sessions
                              .firstWhere((s) => s.id == sessionId);
                          _showRenameDialog(
                            context,
                            viewModel,
                            sessionId,
                            session.title,
                          );
                        },
                        onDeleteSession: (sessionId) {
                          _showDeleteSessionDialog(
                            context,
                            viewModel,
                            sessionId,
                          );
                        },
                      ),
                    ),
                  ),

                  // bagian footer
                  Container(
                    padding: const EdgeInsets.fromLTRB(8, 8, 8, 8),
                    decoration: BoxDecoration(
                      color: isDark
                          ? AppColors.backgroundDark
                          : AppColors.backgroundLight,
                      border: Border(
                        top: BorderSide(
                          color: isDark
                              ? Colors.white.withValues(alpha: 0.05)
                              : AppColors.slate200,
                        ),
                      ),
                    ),
                    child: Column(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        // navigasi tentang
                        DrawerFooterNavigation(
                          onAbout: () {
                            Navigator.pop(context);
                            AppAboutDialog.show(context);
                          },
                        ),
                        // profil pengguna dengan logout
                        DrawerUserProfile(
                          displayName: FirebaseAuth.instance.currentUser?.displayName,
                          avatarUrl: FirebaseAuth.instance.currentUser?.photoURL,
                          onLogout: () async {
                            final viewModel = context.read<ChatViewModel>();
                            await AuthService().signOut();
                            viewModel.clearAllSessions();
                            if (!context.mounted) return;
                            Navigator.of(context).pushNamedAndRemoveUntil(
                              '/',
                              (route) => false,
                            );
                          },
                        ),
                      ],
                    ),
                  ),
                ],
              );
            },
          ),
        ),
      ),
    );
  }

  // widget search bar buat filter sesi chat
  Widget _buildSearchBar(bool isDark) {
    return Padding(
      padding: const EdgeInsets.fromLTRB(16, 0, 16, 12),
      child: TextField(
        controller: _searchController,
        style: GoogleFonts.roboto(
          fontSize: 14,
          color: isDark ? Colors.white : AppColors.slate900,
        ),
        decoration: InputDecoration(
          hintText: AppMessages.searchConversationHint,
          hintStyle: GoogleFonts.roboto(
            fontSize: 14,
            color: isDark ? AppColors.slate500 : AppColors.slate400,
          ),
          prefixIcon: Icon(
            Icons.search,
            size: 20,
            color: isDark ? AppColors.slate500 : AppColors.slate400,
          ),
          suffixIcon: _searchQuery.isNotEmpty
              ? IconButton(
                  icon: Icon(
                    Icons.close,
                    size: 18,
                    color: isDark ? AppColors.slate400 : AppColors.slate500,
                  ),
                  onPressed: () => _searchController.clear(),
                  splashRadius: 18,
                )
              : null,
          filled: true,
          fillColor: isDark
              ? AppColors.surfaceDark.withValues(alpha: 0.5)
              : AppColors.slate100,
          contentPadding: const EdgeInsets.symmetric(horizontal: 0, vertical: 10),
          border: OutlineInputBorder(
            borderRadius: BorderRadius.circular(10),
            borderSide: BorderSide.none,
          ),
          focusedBorder: OutlineInputBorder(
            borderRadius: BorderRadius.circular(10),
            borderSide: const BorderSide(color: AppColors.primary, width: 1),
          ),
        ),
      ),
    );
  }

  // dialog buat ganti nama obrolan
  void _showRenameDialog(
    BuildContext context,
    ChatViewModel viewModel,
    String sessionId,
    String currentTitle,
  ) {
    final controller = TextEditingController(text: currentTitle);
    final isDark = Theme.of(context).brightness == Brightness.dark;

    showDialog(
      context: context,
      builder: (ctx) {
        return AlertDialog(
          backgroundColor:
              isDark ? AppColors.drawerSurface : Colors.white,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(16),
          ),
          title: Text(
            AppMessages.renameConversationTitle,
            style: GoogleFonts.roboto(
              fontWeight: FontWeight.w600,
              color: isDark ? Colors.white : AppColors.slate900,
            ),
          ),
          content: TextField(
            controller: controller,
            autofocus: true,
            style: GoogleFonts.roboto(
              color: isDark ? Colors.white : AppColors.slate900,
            ),
            decoration: InputDecoration(
              hintText: AppMessages.renameConversationHint,
              hintStyle: GoogleFonts.roboto(
                color: isDark ? AppColors.slate500 : AppColors.slate400,
              ),
              filled: true,
              fillColor: isDark
                  ? AppColors.backgroundDark
                  : AppColors.slate100,
              border: OutlineInputBorder(
                borderRadius: BorderRadius.circular(12),
                borderSide: BorderSide.none,
              ),
              focusedBorder: OutlineInputBorder(
                borderRadius: BorderRadius.circular(12),
                borderSide: const BorderSide(color: AppColors.primary),
              ),
            ),
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.pop(ctx),
              child: Text(
                AppMessages.actionCancel,
                style: GoogleFonts.roboto(
                  color: isDark ? AppColors.slate400 : AppColors.slate500,
                ),
              ),
            ),
            TextButton(
              onPressed: () {
                final newTitle = controller.text.trim();
                if (newTitle.isNotEmpty) {
                  viewModel.renameSession(sessionId, newTitle);
                }
                Navigator.pop(ctx);
              },
              child: Text(
                AppMessages.actionSave,
                style: GoogleFonts.roboto(
                  fontWeight: FontWeight.w600,
                  color: AppColors.primary,
                ),
              ),
            ),
          ],
        );
      },
    );
  }

  // dialog konfirmasi hapus sesi chat
  void _showDeleteSessionDialog(
    BuildContext context,
    ChatViewModel viewModel,
    String sessionId,
  ) {
    final isDark = Theme.of(context).brightness == Brightness.dark;

    showDialog(
      context: context,
      builder: (ctx) {
        return AlertDialog(
          backgroundColor:
              isDark ? AppColors.drawerSurface : Colors.white,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(16),
          ),
          title: Row(
            children: [
              Icon(Icons.warning_amber_rounded,
                  color: Colors.redAccent, size: 24),
              const SizedBox(width: 10),
              Flexible(
                child: Text(
                  AppMessages.deleteConversationTitle,
                  style: GoogleFonts.roboto(
                    fontWeight: FontWeight.w600,
                    color: isDark ? Colors.white : AppColors.slate900,
                  ),
                ),
              ),
            ],
          ),
          content: Text(
            AppMessages.deleteConversationContent,
            style: GoogleFonts.roboto(
              fontSize: 14,
              height: 1.5,
              color: isDark ? AppColors.slate300 : AppColors.slate700,
            ),
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.pop(ctx),
              child: Text(
                AppMessages.actionCancel,
                style: GoogleFonts.roboto(
                  color: isDark ? AppColors.slate400 : AppColors.slate500,
                ),
              ),
            ),
            TextButton(
              onPressed: () {
                viewModel.deleteSession(sessionId);
                Navigator.pop(ctx);
              },
              child: Text(
                AppMessages.actionDelete,
                style: GoogleFonts.roboto(
                  fontWeight: FontWeight.w600,
                  color: Colors.redAccent,
                ),
              ),
            ),
          ],
        );
      },
    );
  }
}
