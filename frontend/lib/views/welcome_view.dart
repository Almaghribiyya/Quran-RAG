import 'dart:async';

import 'package:flutter/material.dart';
import 'package:firebase_auth/firebase_auth.dart';
import '../config/app_theme.dart';
import '../services/auth_service.dart';
import '../services/auth_flow_service.dart';
import '../services/firestore_service.dart';
import 'widgets/welcome/logo_glow_widget.dart';
import 'widgets/welcome/title_section.dart';
import 'widgets/welcome/image_grid_decoration.dart';
import 'widgets/welcome/google_sign_in_button.dart';
import 'widgets/welcome/email_sign_in_button.dart';
import 'widgets/welcome/terms_text.dart';

// halaman welcome fullscreen, jadi entry point utama pengganti SplashView
// layout dibagi dua: atas branding (logo + judul), bawah grid gambar + tombol aksi + terms
class WelcomeView extends StatefulWidget {
  const WelcomeView({super.key});

  @override
  State<WelcomeView> createState() => _WelcomeViewState();
}

class _WelcomeViewState extends State<WelcomeView>
    with SingleTickerProviderStateMixin {
  static const Duration _authTimeout = Duration(seconds: 20);
  static const Duration _ioTimeout = Duration(seconds: 15);

  final AuthService _authService = AuthService();
  final AuthFlowService _authFlowService = const AuthFlowService();
  final FirestoreService _firestoreService = FirestoreService();
  bool _isLoading = false;

  // animasi fade-in waktu pertama masuk
  late final AnimationController _fadeCtrl;
  late final Animation<double> _fadeAnim;

  @override
  void initState() {
    super.initState();
    _fadeCtrl = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 800),
    )..forward();
    _fadeAnim = CurvedAnimation(parent: _fadeCtrl, curve: Curves.easeOut);

    // kalau user sudah login, langsung redirect ke chat
    WidgetsBinding.instance.addPostFrameCallback((_) async {
      await _authFlowService.navigateToChatIfAuthenticated(
        context: context,
        timeout: _ioTimeout,
        clearStack: false,
      );
    });
  }

  @override
  void dispose() {
    _fadeCtrl.dispose();
    super.dispose();
  }

  // handler autentikasi

  void _showError(String message) {
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(message),
        backgroundColor: Colors.red[700],
        behavior: SnackBarBehavior.floating,
      ),
    );
  }

  Future<void> _handleGoogleSignIn() async {
    if (_isLoading) return;
    setState(() => _isLoading = true);

    try {
      final result = await _authService
          .signInWithGoogle()
          .timeout(_authTimeout);
      if (result == null && FirebaseAuth.instance.currentUser == null) {
        _showError(
          'Login Google dibatalkan atau gagal. '
          'Jika terus gagal, pastikan konfigurasi OAuth Firebase (SHA-1/SHA-256) sudah benar.',
        );
        return;
      }
      if (!mounted) return;
      await _authFlowService.completePostAuthFlow(
        context: context,
        firestoreService: _firestoreService,
        timeout: _ioTimeout,
      );
    } on TimeoutException {
      if (FirebaseAuth.instance.currentUser == null) {
        _showError('Login Google timeout. Coba lagi.');
      }
    } catch (e) {
      if (FirebaseAuth.instance.currentUser == null) {
        _showError('Login Google gagal. Silakan coba lagi.');
      }
    } finally {
      if (mounted) {
        await _authFlowService.navigateToChatIfAuthenticated(
          context: context,
          timeout: _ioTimeout,
        );
      }
      if (mounted) {
        setState(() => _isLoading = false);
      }
    }
  }

  void _handleEmailSignIn() {
    Navigator.pushNamed(context, '/login');
  }

  // tampilan utama

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: Stack(
        children: [
          // efek glow di background
          _buildBackgroundGlow(),
          // konten utama
          SafeArea(
            child: FadeTransition(
              opacity: _fadeAnim,
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 16),
                child: ConstrainedBox(
                  constraints: BoxConstraints(
                    minHeight: MediaQuery.of(context).size.height * 0.9,
                  ),
                  child: Column(
                    children: [
                      const SizedBox(height: 32),
                      // bagian atas: branding
                      const Expanded(
                        child: Column(
                          mainAxisAlignment: MainAxisAlignment.center,
                          children: [
                            LogoGlowWidget(),
                            SizedBox(height: 32),
                            TitleSection(),
                          ],
                        ),
                      ),
                      // bagian bawah: grid gambar + tombol
                      Column(
                        children: [
                          const ImageGridDecoration(),
                          const SizedBox(height: 32),
                          // tombol-tombol aksi
                          _buildButtons(),
                          const TermsText(),
                          const SizedBox(height: 32),
                        ],
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
          // overlay loading saat proses login
          if (_isLoading) _buildLoadingOverlay(),
        ],
      ),
    );
  }

  Widget _buildBackgroundGlow() {
    return Positioned(
      top: MediaQuery.of(context).size.height * 0.25,
      left: MediaQuery.of(context).size.width / 2 - 128,
      child: IgnorePointer(
        child: Container(
          width: 256,
          height: 256,
          decoration: BoxDecoration(
            shape: BoxShape.circle,
            boxShadow: [
              BoxShadow(
                color: AppColors.primary.withValues(alpha: 0.20),
                blurRadius: 100,
                spreadRadius: 40,
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildButtons() {
    return Column(
      children: [
        GoogleSignInButton(onPressed: _handleGoogleSignIn),
        const SizedBox(height: 12),
        EmailSignInButton(onPressed: _handleEmailSignIn),
      ],
    );
  }

  Widget _buildLoadingOverlay() {
    return Positioned.fill(
      child: Container(
        color: AppColors.backgroundDark.withValues(alpha: 0.60),
        child: const Center(
          child: CircularProgressIndicator(
            color: AppColors.primary,
            strokeWidth: 3,
          ),
        ),
      ),
    );
  }
}
