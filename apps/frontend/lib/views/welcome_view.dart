import 'dart:async';

import 'package:flutter/material.dart';
import 'package:firebase_auth/firebase_auth.dart';
import '../config/app_messages.dart';
import '../config/app_theme.dart';
import '../services/auth_service.dart';
import '../services/auth_flow_service.dart';
import '../services/firestore_service.dart';
import 'widgets/welcome/logo_glow_widget.dart';
import 'widgets/welcome/title_section.dart';
import 'widgets/welcome/image_grid_decoration.dart';
import 'widgets/welcome/google_sign_in_button.dart';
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
        _showError(AppMessages.googleSignInCancelledOrFailed);
        return;
      }
      if (!mounted) return;
      await _authFlowService.completePostAuthFlow(
        context: context,
        firestoreService: _firestoreService,
        timeout: _ioTimeout,
      );
    } on UnsupportedError catch (e) {
      _showError(e.message?.toString() ?? AppMessages.googleSignInFailed);
    } on TimeoutException {
      if (FirebaseAuth.instance.currentUser == null) {
        _showError(AppMessages.googleSignInTimeout);
      }
    } catch (e) {
      if (FirebaseAuth.instance.currentUser == null) {
        _showError(AppMessages.googleSignInFailed);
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
                child: LayoutBuilder(
                  builder: (context, constraints) {
                    final isCompactHeight = constraints.maxHeight < 720;

                    if (isCompactHeight) {
                      return SingleChildScrollView(
                        padding: const EdgeInsets.only(top: 24, bottom: 24),
                        child: Column(
                          children: [
                            const LogoGlowWidget(),
                            const SizedBox(height: 24),
                            const TitleSection(),
                            const SizedBox(height: 24),
                            const ImageGridDecoration(),
                            const SizedBox(height: 24),
                            _buildButtons(),
                            const SizedBox(height: 16),
                            const TermsText(),
                          ],
                        ),
                      );
                    }

                    return ConstrainedBox(
                      constraints: BoxConstraints(minHeight: constraints.maxHeight),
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
                    );
                  },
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
    return GoogleSignInButton(onPressed: _handleGoogleSignIn);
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
