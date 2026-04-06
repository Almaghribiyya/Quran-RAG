import 'package:flutter/material.dart';
import 'package:firebase_auth/firebase_auth.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:provider/provider.dart';
import '../config/app_theme.dart';
import '../services/auth_service.dart';
import '../viewmodels/chat_viewmodel.dart';

// halaman pengaturan aplikasi
class SettingsView extends StatelessWidget {
  const SettingsView({super.key});

  @override
  Widget build(BuildContext context) {
    final isDark = Theme.of(context).brightness == Brightness.dark;
    final user = FirebaseAuth.instance.currentUser;

    return Scaffold(
      backgroundColor:
          isDark ? AppColors.backgroundDark : AppColors.backgroundLight,
      body: Column(
        children: [
          // header
          _SettingsHeader(isDark: isDark),

          // konten utama
          Expanded(
            child: SingleChildScrollView(
              physics: const BouncingScrollPhysics(
                parent: AlwaysScrollableScrollPhysics(),
              ),
              child: Column(
                children: [
                  // profil
                  _ProfileSection(user: user, isDark: isDark),

                  // tombol keluar
                  Padding(
                    padding: const EdgeInsets.fromLTRB(16, 24, 16, 0),
                    child: _LogoutButton(
                      isDark: isDark,
                      onTap: () => _handleLogout(context),
                    ),
                  ),

                  // label versi
                  Padding(
                    padding: const EdgeInsets.only(top: 16, bottom: 32),
                    child: Text(
                      "Qur'an RAG v1.0.0",
                      style: GoogleFonts.roboto(
                        fontSize: 12,
                        color: isDark ? AppColors.slate700 : AppColors.slate400,
                      ),
                    ),
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }

  // aksi

  void _handleLogout(BuildContext context) async {
    final navigator = Navigator.of(context);
    context.read<ChatViewModel>().clearAllSessions();
    await AuthService().signOut();
    navigator.pushNamedAndRemoveUntil('/', (route) => false);
  }
}

// widget header pengaturan
class _SettingsHeader extends StatelessWidget {
  const _SettingsHeader({required this.isDark});

  final bool isDark;

  @override
  Widget build(BuildContext context) {
    return Container(
      decoration: BoxDecoration(
        color: isDark
            ? AppColors.backgroundDark.withValues(alpha: 0.80)
            : AppColors.backgroundLight.withValues(alpha: 0.80),
        border: Border(
          bottom: BorderSide(
            color: isDark
                ? AppColors.slate700.withValues(alpha: 0.50)
                : AppColors.slate200,
          ),
        ),
      ),
      child: SafeArea(
        bottom: false,
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 4, vertical: 4),
          child: Row(
            children: [
              // tombol tutup
              IconButton(
                onPressed: () => Navigator.pop(context),
                icon: Icon(
                  Icons.close,
                  size: 24,
                  color: isDark ? AppColors.slate300 : AppColors.slate500,
                ),
                style: IconButton.styleFrom(
                  shape: const CircleBorder(),
                  padding: const EdgeInsets.all(8),
                ),
              ),
              // judul tengah
              Expanded(
                child: Text(
                  'Pengaturan',
                  textAlign: TextAlign.center,
                  style: GoogleFonts.roboto(
                    fontSize: 18,
                    fontWeight: FontWeight.w700,
                    color: isDark ? Colors.white : AppColors.slate900,
                  ),
                ),
              ),
              // penyeimbang biar judul tetap di tengah
              const SizedBox(width: 48),
            ],
          ),
        ),
      ),
    );
  }
}

// bagian profil pengguna
class _ProfileSection extends StatelessWidget {
  const _ProfileSection({required this.user, required this.isDark});

  final User? user;
  final bool isDark;

  @override
  Widget build(BuildContext context) {
    final displayName = user?.displayName ?? 'Pengguna';
    final email = user?.email ?? '';
    final photoUrl = user?.photoURL;

    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 32),
      child: Column(
        children: [
          // avatar
          Container(
            width: 96,
            height: 96,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              border: Border.all(
                color: isDark ? AppColors.surfaceDark : AppColors.slate200,
                width: 4,
              ),
              boxShadow: [
                BoxShadow(
                  color: Colors.black.withValues(alpha: 0.15),
                  blurRadius: 20,
                  offset: const Offset(0, 8),
                ),
              ],
            ),
            child: ClipOval(
              child: photoUrl != null && photoUrl.isNotEmpty
                  ? Image.network(
                      photoUrl,
                      fit: BoxFit.cover,
                      errorBuilder: (_, __, ___) =>
                          _fallbackAvatar(displayName),
                    )
                  : _fallbackAvatar(displayName),
            ),
          ),
          const SizedBox(height: 16),
          // nama
          Text(
            displayName,
            style: GoogleFonts.roboto(
              fontSize: 20,
              fontWeight: FontWeight.w700,
              color: isDark ? Colors.white : AppColors.slate900,
            ),
          ),
          const SizedBox(height: 4),
          // email
          Text(
            email,
            style: GoogleFonts.roboto(
              fontSize: 14,
              fontWeight: FontWeight.w500,
              color: isDark ? AppColors.slate400 : AppColors.slate500,
            ),
          ),
        ],
      ),
    );
  }

  Widget _fallbackAvatar(String name) {
    final initials = name
        .split(' ')
        .where((w) => w.isNotEmpty)
        .take(2)
        .map((w) => w[0].toUpperCase())
        .join();

    return Container(
      color: AppColors.primary.withValues(alpha: 0.20),
      alignment: Alignment.center,
      child: Text(
        initials.isEmpty ? '?' : initials,
        style: GoogleFonts.roboto(
          fontSize: 32,
          fontWeight: FontWeight.w700,
          color: AppColors.primary,
        ),
      ),
    );
  }
}


// tombol logout
class _LogoutButton extends StatelessWidget {
  const _LogoutButton({required this.isDark, required this.onTap});

  final bool isDark;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    return InkWell(
      onTap: onTap,
      borderRadius: BorderRadius.circular(12),
      child: Container(
        width: double.infinity,
        padding: const EdgeInsets.symmetric(vertical: 16),
        decoration: BoxDecoration(
          borderRadius: BorderRadius.circular(12),
          color: isDark
              ? const Color(0xFF7F1D1D).withValues(alpha: 0.10)
              : const Color(0xFFFEF2F2),
        ),
        child: Center(
          child: Text(
            'Keluar',
            style: GoogleFonts.roboto(
              fontSize: 16,
              fontWeight: FontWeight.w600,
              color: isDark ? const Color(0xFFF87171) : const Color(0xFFDC2626),
            ),
          ),
        ),
      ),
    );
  }
}

