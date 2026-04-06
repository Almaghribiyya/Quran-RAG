import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';
import '../../../config/app_theme.dart';
import '../common/auth_cta_button.dart';

// Tombol sekunder "Masuk / Daftar" dengan ikon email dan animasi tekan
class EmailSignInButton extends StatefulWidget {
  const EmailSignInButton({super.key, required this.onPressed});

  final VoidCallback onPressed;

  @override
  State<EmailSignInButton> createState() => _EmailSignInButtonState();
}

class _EmailSignInButtonState extends State<EmailSignInButton> {
  @override
  Widget build(BuildContext context) {
    final isDark = Theme.of(context).brightness == Brightness.dark;

    return AuthCtaButton(
      onPressed: widget.onPressed,
      backgroundColor: Colors.transparent,
      borderColor: isDark ? AppColors.borderDark : AppColors.borderLight,
      child: Row(
        mainAxisAlignment: MainAxisAlignment.center,
        children: [
          Icon(
            Icons.mail_outlined,
            size: 20,
            color: isDark ? AppColors.textMutedDark : AppColors.textMuted,
          ),
          const SizedBox(width: 12),
          Text(
            'Masuk / Daftar',
            style: GoogleFonts.roboto(
              fontSize: 16,
              fontWeight: FontWeight.w700,
              color: isDark ? const Color(0xFFE2E8F0) : AppColors.textDark,
            ),
          ),
        ],
      ),
    );
  }
}
