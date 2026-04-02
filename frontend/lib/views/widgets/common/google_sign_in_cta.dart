import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../../config/app_theme.dart';
import 'auth_cta_button.dart';
import 'google_brand_icon.dart';

enum GoogleSignInCtaVariant { filled, outlined }

class GoogleSignInCta extends StatefulWidget {
  const GoogleSignInCta({
    super.key,
    required this.onPressed,
    this.variant = GoogleSignInCtaVariant.filled,
    this.enabled = true,
    this.label = 'Masuk dengan Google',
  });

  final VoidCallback onPressed;
  final GoogleSignInCtaVariant variant;
  final bool enabled;
  final String label;

  @override
  State<GoogleSignInCta> createState() => _GoogleSignInCtaState();
}

class _GoogleSignInCtaState extends State<GoogleSignInCta> {
  @override
  Widget build(BuildContext context) {
    final isFilled = widget.variant == GoogleSignInCtaVariant.filled;

    final backgroundColor = isFilled
        ? (widget.enabled ? AppColors.primary : AppColors.primary.withValues(alpha: 0.5))
        : AppColors.surfaceDark.withValues(alpha: widget.enabled ? 0.5 : 0.35);

    final borderColor = isFilled
        ? Colors.transparent
        : AppColors.gray800.withValues(alpha: widget.enabled ? 1.0 : 0.6);

    final textColor = isFilled ? AppColors.backgroundDark : Colors.white;
    final fontSize = isFilled ? 16.0 : 14.0;

    return AuthCtaButton(
      onPressed: widget.onPressed,
      enabled: widget.enabled,
      backgroundColor: backgroundColor,
      borderColor: borderColor,
      child: Row(
        mainAxisAlignment: MainAxisAlignment.center,
        children: [
          const GoogleBrandIcon(size: 20),
          const SizedBox(width: 12),
          Text(
            widget.label,
            style: GoogleFonts.roboto(
              fontSize: fontSize,
              fontWeight: FontWeight.w700,
              color: textColor,
            ),
          ),
        ],
      ),
    );
  }
}
