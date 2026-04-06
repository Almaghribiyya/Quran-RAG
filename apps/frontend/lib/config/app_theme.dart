import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

/// Palet warna utama:
/// - Charcoal: background utama & teks
/// - Emerald Green: aksen & bubble user
/// - Sage Green: bubble AI & elemen sekunder
abstract final class AppColors {
  // ─── Emerald palette (maksimal 3 warna inti) ────────────────
  static const Color emeraldBg = Color(0xFF052E2B);
  static const Color emeraldSurface = Color(0xFF0B4F47);
  static const Color emeraldAccent = Color(0xFF10B981);

  // Alias token utama
  static const Color primary = emeraldAccent;
  static const Color primaryLight = emeraldAccent;
  static const Color primaryDark = emeraldAccent;

  static const Color backgroundLight = emeraldBg;
  static const Color backgroundDark = emeraldBg;
  static const Color surfaceDark = emeraldSurface;

  // ─── Text ─────────────────────────────────────────────────────
  static const Color textDark = Color(0xFFF3FFFA);
  static const Color textLight = Color(0xFFF3FFFA);
  static const Color textMuted = Color(0xFFB9DDD3);
  static const Color textMutedDark = Color(0xFFB9DDD3);

  // ─── Border ───────────────────────────────────────────────────
  static const Color borderDark = emeraldSurface;
  static const Color borderLight = emeraldSurface;

  // ─── Chat-specific ────────────────────────────────────────────
  static const Color chatBg = emeraldBg;
  static const Color bubbleAi = emeraldSurface;
  static const Color bubbleUser = emeraldAccent;
  static const Color inputSurface = emeraldSurface;
  static const Color gray200 = Color(0xFFE8F7F2);
  static const Color gray400 = Color(0xFFB9DDD3);
  static const Color gray500 = Color(0xFF8FC5B5);
  static const Color gray600 = emeraldSurface;
  static const Color gray700 = emeraldSurface;
  static const Color gray800 = emeraldBg;

  // ─── Sage Green (secondaries) ─────────────────────────────────
  static const Color sageLight = emeraldAccent;
  static const Color sageMuted = emeraldSurface;

  // ─── Drawer ───────────────────────────────────────────────────
  static const Color drawerSurface = emeraldSurface;
  static const Color slate100 = Color(0xFFE8F7F2);
  static const Color slate200 = Color(0xFFD5EEE6);
  static const Color slate300 = Color(0xFFB9DDD3);
  static const Color slate400 = Color(0xFF8FC5B5);
  static const Color slate500 = Color(0xFF7CB9A8);
  static const Color slate700 = emeraldSurface;
  static const Color slate900 = emeraldBg;
  static const Color scrollThumb = emeraldAccent;
}

// konfigurasi tema aplikasi tunggal (sesuai desain hijau-charcoal)
abstract final class AppTheme {
  static ThemeData get app {
    final base = ThemeData.dark(useMaterial3: true);
    return base.copyWith(
      scaffoldBackgroundColor: AppColors.backgroundDark,
      colorScheme: ColorScheme.dark(
        primary: AppColors.primary,
        secondary: AppColors.primaryLight,
        surface: AppColors.surfaceDark,
        onPrimary: Colors.white,
        onSurface: AppColors.textLight,
      ),
      textTheme: _buildTextTheme(base.textTheme, Colors.white),
      elevatedButtonTheme: ElevatedButtonThemeData(
        style: ElevatedButton.styleFrom(
          backgroundColor: AppColors.primary,
          foregroundColor: Colors.white,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(12),
          ),
          minimumSize: const Size(double.infinity, 56),
          textStyle: GoogleFonts.roboto(
            fontSize: 16,
            fontWeight: FontWeight.w700,
          ),
        ),
      ),
      outlinedButtonTheme: OutlinedButtonThemeData(
        style: OutlinedButton.styleFrom(
          foregroundColor: AppColors.textMutedDark,
          side: const BorderSide(color: AppColors.borderDark),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(12),
          ),
          minimumSize: const Size(double.infinity, 56),
          textStyle: GoogleFonts.roboto(
            fontSize: 16,
            fontWeight: FontWeight.w700,
          ),
        ),
      ),
      appBarTheme: AppBarTheme(
        backgroundColor: AppColors.backgroundDark,
        elevation: 0,
        centerTitle: true,
        iconTheme: const IconThemeData(color: Colors.white),
        titleTextStyle: GoogleFonts.roboto(
          color: Colors.white,
          fontSize: 18,
          fontWeight: FontWeight.bold,
        ),
      ),
    );
  }

  // Alias kompatibilitas agar referensi lama tidak rusak.
  static ThemeData get dark => app;
  static ThemeData get light => app;

  // text theme yang dipakai bersama oleh kedua mode tema
  static TextTheme _buildTextTheme(TextTheme base, Color defaultColor) {
    return GoogleFonts.robotoTextTheme(base).copyWith(
      displayLarge: GoogleFonts.roboto(
        fontSize: 36,
        fontWeight: FontWeight.w800,
        letterSpacing: -0.5,
        color: defaultColor,
      ),
      headlineMedium: GoogleFonts.roboto(
        fontSize: 28,
        fontWeight: FontWeight.w700,
        letterSpacing: -0.25,
        color: defaultColor,
      ),
      titleLarge: GoogleFonts.roboto(
        fontSize: 22,
        fontWeight: FontWeight.w700,
        color: defaultColor,
      ),
      bodyLarge: GoogleFonts.roboto(
        fontSize: 18,
        fontWeight: FontWeight.w500,
        color: defaultColor,
      ),
      bodyMedium: GoogleFonts.roboto(
        fontSize: 16,
        fontWeight: FontWeight.w400,
        color: defaultColor,
      ),
      bodySmall: GoogleFonts.roboto(
        fontSize: 12,
        fontWeight: FontWeight.w400,
        color: defaultColor,
      ),
    );
  }
}
