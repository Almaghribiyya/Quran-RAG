/// Why: File ini menyajikan layout visual profil untuk memeriksa identitas pengguna aktif.
/// Kegunaan & Manfaat: Menampilkan rangkuman ringkas data akun (Avatar, Nama Lengkap, Alamat Email) hasil ekstraksi Firebase Auth, serta menyediakan tombol aksi logout terenkapsulasi secara aman.
/// 
/// Referensi & Dependensi:
/// - CachedNetworkImage Manager: https://pub.dev/packages/cached_network_image
/// - Google Fonts Component Injection
library;

import 'package:flutter/material.dart';
import 'package:firebase_auth/firebase_auth.dart';
import 'package:provider/provider.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:cached_network_image/cached_network_image.dart';
import '../config/app_messages.dart';
import '../config/app_theme.dart';
import '../services/auth_service.dart';
import '../viewmodels/chat_viewmodel.dart';

class ProfileView extends StatelessWidget {
  const ProfileView({super.key});

  @override
  Widget build(BuildContext context) {
    final user = FirebaseAuth.instance.currentUser;
    final isDark = Theme.of(context).brightness == Brightness.dark;

    return Scaffold(
      appBar: AppBar(
        title: Text(
          AppMessages.userProfileTitle,
          style: GoogleFonts.roboto(fontWeight: FontWeight.bold),
        ),
        elevation: 0,
        backgroundColor: Colors.transparent,
      ),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(24),
        child: Column(
          children: [
            const SizedBox(height: 20),
            // Avatar Section: Kerangka pembentuk visual bingkai lingkar foto pengguna
            Center(
              child: Stack(
                children: [
                  Container(
                    width: 120,
                    height: 120,
                    decoration: const BoxDecoration(
                      shape: BoxShape.circle,
                      gradient: LinearGradient(
                        colors: [AppColors.primaryLight, AppColors.primary],
                      ),
                    ),
                    padding: const EdgeInsets.all(4),
                    child: Container(
                      decoration: BoxDecoration(
                        shape: BoxShape.circle,
                        color: isDark ? AppColors.surfaceDark : Colors.white,
                      ),
                      child: ClipOval(
                        // Evaluasi kondisional ketersediaan tautan foto (Image provider resolution logic)
                        child: user?.photoURL != null
                            ? CachedNetworkImage(
                                imageUrl: user!.photoURL!,
                                fit: BoxFit.cover,
                              )
                            : const Icon(Icons.person, size: 60),
                      ),
                    ),
                  ),
                ],
              ),
            ),
            const SizedBox(height: 24),
            // User Info Layout: Penayangan data nama dan email teks terstruktur
            Text(
              user?.displayName ?? AppMessages.defaultUserName,
              style: GoogleFonts.roboto(
                fontSize: 24,
                fontWeight: FontWeight.bold,
                color: isDark ? Colors.white : AppColors.slate900,
              ),
            ),
            Text(
              user?.email ?? '',
              style: GoogleFonts.roboto(
                fontSize: 16,
                color: AppColors.slate500,
              ),
            ),
            const SizedBox(height: 48),
            // Sektor Pemicu Tombol Aksi Keluar Akun (Sign-out Action Controller)
            _ProfileTile(
              key: const Key('profile_logout_button'),
              icon: Icons.logout,
              title: AppMessages.logoutAccountTitle,
              color: Colors.redAccent,
              onTap: () async {
                // Menampilkan dialog konfirmasi intervensi penutupan sesi auth
                final confirm = await showDialog<bool>(
                  context: context,
                  builder: (context) => AlertDialog(
                    title: const Text(AppMessages.logoutDialogTitle),
                    content: const Text(AppMessages.logoutDialogContent),
                    actions: [
                      TextButton(
                        onPressed: () => Navigator.pop(context, false),
                        child: const Text(AppMessages.actionCancel),
                      ),
                      TextButton(
                        onPressed: () => Navigator.pop(context, true),
                        child: const Text(
                          AppMessages.logoutDialogTitle,
                          style: TextStyle(color: Colors.redAccent),
                        ),
                      ),
                    ],
                  ),
                );

                if (confirm == true) {
                  if (!context.mounted) return;
                  final viewModel = context.read<ChatViewModel>();
                  // Eksekusi pelepasan token ganda (Firebase + Google Sign-In backend)
                  await AuthService().signOut();
                  // Reset lokal state memori obrolan agar tidak terjadi kebocoran kebocoran riwayat data
                  viewModel.clearAllSessions();
                  if (!context.mounted) return;
                  Navigator.of(context).pushNamedAndRemoveUntil('/', (route) => false);
                }
              },
            ),
          ],
        ),
      ),
    );
  }
}

class _ProfileTile extends StatelessWidget {
  final IconData icon;
  final String title;
  final VoidCallback onTap;
  final Color? color;

  const _ProfileTile({
    super.key,
    required this.icon,
    required this.title,
    required this.onTap,
    this.color,
  });

  @override
  Widget build(BuildContext context) {
    final isDark = Theme.of(context).brightness == Brightness.dark;
    return ListTile(
      onTap: onTap,
      leading: Icon(icon, color: color ?? (isDark ? Colors.white : AppColors.slate700)),
      title: Text(
        title,
        style: GoogleFonts.roboto(
          fontWeight: FontWeight.w500,
          color: color ?? (isDark ? Colors.white : AppColors.slate900),
        ),
      ),
      trailing: const Icon(Icons.chevron_right, size: 20),
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
    );
  }
}