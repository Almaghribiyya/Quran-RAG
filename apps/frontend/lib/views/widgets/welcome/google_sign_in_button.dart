import 'package:flutter/material.dart';

import '../common/google_sign_in_cta.dart';

// Tombol utama "Masuk dengan Google" dengan logo dan animasi tekan
class GoogleSignInButton extends StatefulWidget {
  const GoogleSignInButton({super.key, required this.onPressed});

  final VoidCallback onPressed;

  @override
  State<GoogleSignInButton> createState() => _GoogleSignInButtonState();
}

class _GoogleSignInButtonState extends State<GoogleSignInButton> {
  @override
  Widget build(BuildContext context) {
    return GoogleSignInCta(
      onPressed: widget.onPressed,
      variant: GoogleSignInCtaVariant.filled,
    );
  }
}
