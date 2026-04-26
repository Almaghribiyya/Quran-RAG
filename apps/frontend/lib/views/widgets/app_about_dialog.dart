import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../config/app_theme.dart';

class AppAboutDialog extends StatelessWidget {
  const AppAboutDialog({
    super.key,
    this.isFirstLogin = false,
  });

  final bool isFirstLogin;

  static Future<void> show(
    BuildContext context, {
    bool isFirstLogin = false,
  }) {
    return showDialog<void>(
      context: context,
      barrierDismissible: !isFirstLogin,
      builder: (_) => AppAboutDialog(isFirstLogin: isFirstLogin),
    );
  }

  @override
  Widget build(BuildContext context) {
    final isDark = Theme.of(context).brightness == Brightness.dark;

    return AlertDialog(
      backgroundColor: isDark ? AppColors.drawerSurface : Colors.white,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(20),
      ),
      titlePadding: const EdgeInsets.fromLTRB(24, 24, 24, 8),
      contentPadding: const EdgeInsets.fromLTRB(24, 8, 24, 0),
      actionsPadding: const EdgeInsets.fromLTRB(16, 8, 16, 16),
      title: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Container(
            width: 44,
            height: 44,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              color: AppColors.primary.withValues(alpha: 0.16),
            ),
            child: const Icon(
              Icons.menu_book_rounded,
              color: AppColors.primary,
            ),
          ),
          const SizedBox(width: 14),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  "Qur'an RAG",
                  style: GoogleFonts.roboto(
                    fontSize: 20,
                    fontWeight: FontWeight.w700,
                    color: isDark ? Colors.white : AppColors.slate900,
                  ),
                ),
                const SizedBox(height: 4),
                Text(
                  isFirstLogin
                      ? 'Selamat datang. Berikut panduan singkat agar Anda nyaman memakai aplikasi ini.'
                      : 'Informasi aplikasi, cakupan data, dan panduan penggunaan.',
                  style: GoogleFonts.roboto(
                    fontSize: 13,
                    height: 1.45,
                    color: isDark ? AppColors.slate400 : AppColors.slate500,
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
      content: SingleChildScrollView(
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: [
            _sectionTitle(context, 'Identitas & Tujuan'),
            _bodyText(
              context,
              'Qur\'an RAG adalah aplikasi tanya jawab Al-Qur\'an berbasis AI yang dirancang untuk membantu pengguna menemukan ayat, tafsir, dan informasi surah dengan lebih cepat, relevan, dan mudah dipahami.',
            ),
            const SizedBox(height: 16),
            _sectionTitle(context, 'Kegunaan Utama'),
            _bullet(context, 'Mencari ayat tertentu berdasarkan surah, nomor ayat, atau potongan tema.'),
            _bullet(context, 'Membaca tafsir ayat dengan rujukan yang lebih terarah.'),
            _bullet(context, 'Memahami topik Al-Qur\'an seperti sabar, riba, zakat, akhlak, dan kisah nabi.'),
            _bullet(context, 'Menjawab kebutuhan pengguna awam hingga pengguna yang ingin eksplorasi lebih mendalam.'),
            const SizedBox(height: 16),
            _sectionTitle(context, 'Kapabilitas Sistem'),
            Wrap(
              spacing: 8,
              runSpacing: 8,
              children: const [
                _MetaChip(label: 'Teks Arab'),
                _MetaChip(label: 'Terjemahan Indonesia'),
                _MetaChip(label: 'Transliterasi Latin'),
                _MetaChip(label: 'Tafsir Wajiz'),
                _MetaChip(label: 'Tafsir Tahlili'),
                _MetaChip(label: 'Catatan Kaki'),
                _MetaChip(label: 'Info Surah & Ayat'),
                _MetaChip(label: 'Juz & Halaman'),
                _MetaChip(label: 'Makkiyah / Madaniyah'),
              ],
            ),
            const SizedBox(height: 16),
            _sectionTitle(context, 'Sumber Data & Cakupan'),
            _bodyText(
              context,
              'Aplikasi menggunakan data Al-Qur\'an dan tafsir resmi dari Kementerian Agama Republik Indonesia melalui Lajnah Pentashihan Mushaf Al-Qur\'an (LPMQ), mencakup 114 surah dan 6.236 ayat.',
            ),
            const SizedBox(height: 16),
            _sectionTitle(context, 'Contoh Pertanyaan Yang Cocok'),
            _bullet(context, 'Berikan saya Surah Al-A\'la ayat 1.'),
            _bullet(context, 'Tafsirkan 5 ayat terakhir dari Surah Al-A\'la.'),
            _bullet(context, 'Apa ayat Al-Qur\'an tentang kesabaran?'),
            _bullet(context, 'Surah Al-Mulk memiliki berapa ayat?'),
            _bullet(context, 'Jelaskan makna Al-Baqarah ayat 275 secara ringkas.'),
            const SizedBox(height: 16),
            _sectionTitle(context, 'Panduan Penggunaan'),
            _bullet(context, 'Gunakan nama surah dan nomor ayat jika ingin jawaban paling presisi.'),
            _bullet(context, 'Untuk tema umum, tulis topiknya secara langsung, misalnya: riba, shalat, atau tawakal.'),
            _bullet(context, 'Jika jawaban masih terlalu umum, lanjutkan dengan pertanyaan lanjutan yang lebih spesifik.'),
            _bullet(context, 'Gunakan riwayat percakapan untuk menelusuri ulang diskusi yang pernah Anda lakukan.'),
            const SizedBox(height: 16),
            _sectionTitle(context, 'Catatan Kenyamanan & Keandalan'),
            _bodyText(
              context,
              'Sistem dirancang untuk mengutamakan relevansi dan mengurangi halusinasi. Jika konteks pertanyaan tidak cukup jelas atau berada di luar cakupan data, sistem akan berusaha menjawab dengan jujur, meminta klarifikasi, atau memberi batasan jawaban secara sopan.',
            ),
            const SizedBox(height: 18),
            Container(
              width: double.infinity,
              padding: const EdgeInsets.all(14),
              decoration: BoxDecoration(
                color: AppColors.primary.withValues(alpha: 0.08),
                borderRadius: BorderRadius.circular(14),
                border: Border.all(
                  color: AppColors.primary.withValues(alpha: 0.20),
                ),
              ),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Padding(
                    padding: EdgeInsets.only(top: 2),
                    child: Icon(
                      Icons.lightbulb_outline_rounded,
                      size: 18,
                      color: AppColors.primary,
                    ),
                  ),
                  const SizedBox(width: 10),
                  Expanded(
                    child: Text(
                      'Anda dapat membuka kembali informasi ini kapan saja melalui menu sidebar pada bagian Tentang.',
                      style: GoogleFonts.roboto(
                        fontSize: 13,
                        height: 1.45,
                        color: AppColors.primary,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                  ),
                ],
              ),
            ),
            const SizedBox(height: 8),
          ],
        ),
      ),
      actions: [
        TextButton(
          onPressed: () => Navigator.of(context).pop(),
          child: Text(
            isFirstLogin ? 'Mulai Menggunakan Aplikasi' : 'Tutup',
            style: GoogleFonts.roboto(
              fontWeight: FontWeight.w700,
              color: AppColors.primary,
            ),
          ),
        ),
      ],
    );
  }

  Widget _sectionTitle(BuildContext context, String title) {
    final isDark = Theme.of(context).brightness == Brightness.dark;
    return Text(
      title,
      style: GoogleFonts.roboto(
        fontSize: 14,
        fontWeight: FontWeight.w700,
        color: isDark ? Colors.white : AppColors.slate900,
      ),
    );
  }

  Widget _bodyText(BuildContext context, String text) {
    final isDark = Theme.of(context).brightness == Brightness.dark;
    return Text(
      text,
      style: GoogleFonts.roboto(
        fontSize: 13,
        height: 1.55,
        color: isDark ? AppColors.slate300 : AppColors.slate700,
      ),
    );
  }

  Widget _bullet(BuildContext context, String text) {
    final isDark = Theme.of(context).brightness == Brightness.dark;
    return Padding(
      padding: const EdgeInsets.only(top: 8),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Padding(
            padding: const EdgeInsets.only(top: 6),
            child: Container(
              width: 6,
              height: 6,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                color: isDark ? AppColors.slate400 : AppColors.slate500,
              ),
            ),
          ),
          const SizedBox(width: 10),
          Expanded(
            child: Text(
              text,
              style: GoogleFonts.roboto(
                fontSize: 13,
                height: 1.5,
                color: isDark ? AppColors.slate300 : AppColors.slate700,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class _MetaChip extends StatelessWidget {
  const _MetaChip({required this.label});

  final String label;

  @override
  Widget build(BuildContext context) {
    final isDark = Theme.of(context).brightness == Brightness.dark;
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 8),
      decoration: BoxDecoration(
        color: isDark
            ? AppColors.surfaceDark.withValues(alpha: 0.9)
            : AppColors.slate100,
        borderRadius: BorderRadius.circular(999),
        border: Border.all(
          color: isDark
              ? Colors.white.withValues(alpha: 0.05)
              : AppColors.slate200,
        ),
      ),
      child: Text(
        label,
        style: GoogleFonts.roboto(
          fontSize: 12,
          fontWeight: FontWeight.w500,
          color: isDark ? AppColors.slate300 : AppColors.slate700,
        ),
      ),
    );
  }
}
