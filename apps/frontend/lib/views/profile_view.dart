import 'package:flutter/material.dart';
import 'package:firebase_auth/firebase_auth.dart';
import 'package:provider/provider.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:cached_network_image/cached_network_image.dart';
import 'package:http/http.dart' as http;
import '../config/app_theme.dart';
import '../config/api_config.dart';
import '../services/auth_service.dart';
import '../services/backend_endpoint_service.dart';
import '../viewmodels/chat_viewmodel.dart';

class ProfileView extends StatelessWidget {
  const ProfileView({super.key});

  Future<void> _showBackendEndpointDialog(BuildContext context) async {
    final endpointService = BackendEndpointService();
    final current = await endpointService.getBaseUrl();
    if (!context.mounted) return;

    final controller = TextEditingController(text: current);
    String statusMessage = '';
    bool isSaving = false;

    await showDialog<void>(
      context: context,
      builder: (dialogContext) {
        return StatefulBuilder(
          builder: (dialogContext, setStateDialog) {
            Future<void> validateAndSave() async {
              final raw = controller.text.trim();
              if (raw.isEmpty) {
                setStateDialog(() => statusMessage = 'URL backend tidak boleh kosong.');
                return;
              }

              setStateDialog(() {
                isSaving = true;
                statusMessage = 'Memvalidasi endpoint...';
              });

              final normalized = (raw.startsWith('http://') || raw.startsWith('https://'))
                  ? raw
                  : 'http://$raw';
              final base = normalized.endsWith('/')
                  ? normalized.substring(0, normalized.length - 1)
                  : normalized;

              try {
                final uri = Uri.parse('$base/health');
                final response = await http
                    .get(uri)
                    .timeout(const Duration(seconds: 8));

                if (response.statusCode == 200) {
                  await endpointService.setBaseUrlOverride(base);
                  if (!dialogContext.mounted) return;
                  Navigator.pop(dialogContext);
                  ScaffoldMessenger.of(context).showSnackBar(
                    SnackBar(
                      content: Text('Endpoint backend disimpan: $base'),
                      behavior: SnackBarBehavior.floating,
                    ),
                  );
                } else {
                  setStateDialog(() {
                    isSaving = false;
                    statusMessage =
                        'Endpoint merespons ${response.statusCode}. Pastikan backend benar.';
                  });
                  return;
                }
              } catch (_) {
                setStateDialog(() {
                  isSaving = false;
                  statusMessage =
                      'Gagal menjangkau /health. Pastikan URL benar dan backend aktif.';
                });
                return;
              }
            }

            Future<void> resetToDefault() async {
              await endpointService.clearBaseUrlOverride();
              controller.text = ApiConfig.baseUrl;
              setStateDialog(() {
                statusMessage = 'Endpoint dikembalikan ke default build.';
              });
            }

            return AlertDialog(
              title: const Text('Pengaturan Endpoint Backend'),
              content: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  TextField(
                    controller: controller,
                    decoration: const InputDecoration(
                      labelText: 'Base URL backend',
                      hintText: 'https://xxxx.ngrok-free.dev atau http://192.168.x.x:8000',
                    ),
                  ),
                  const SizedBox(height: 8),
                  Align(
                    alignment: Alignment.centerLeft,
                    child: Text(
                      statusMessage,
                      style: GoogleFonts.roboto(
                        fontSize: 12,
                        color: statusMessage.toLowerCase().contains('gagal')
                            ? Colors.redAccent
                            : AppColors.slate500,
                      ),
                    ),
                  ),
                ],
              ),
              actions: [
                TextButton(
                  onPressed: isSaving ? null : () => Navigator.pop(dialogContext),
                  child: const Text('Tutup'),
                ),
                TextButton(
                  onPressed: isSaving ? null : resetToDefault,
                  child: const Text('Reset Default'),
                ),
                TextButton(
                  onPressed: isSaving ? null : validateAndSave,
                  child: Text(isSaving ? 'Menyimpan...' : 'Simpan'),
                ),
              ],
            );
          },
        );
      },
    );
  }

  @override
  Widget build(BuildContext context) {
    final user = FirebaseAuth.instance.currentUser;
    final isDark = Theme.of(context).brightness == Brightness.dark;

    return Scaffold(
      appBar: AppBar(
        title: Text(
          'Profil Pengguna',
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
            // Avatar Section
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
            // User Info
            Text(
              user?.displayName ?? 'Pengguna',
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
            // Actions
            _ProfileTile(
              icon: Icons.settings_ethernet,
              title: 'Endpoint Backend',
              onTap: () => _showBackendEndpointDialog(context),
            ),
            _ProfileTile(
              icon: Icons.logout,
              title: 'Keluar dari Akun',
              color: Colors.redAccent,
              onTap: () async {
                final confirm = await showDialog<bool>(
                  context: context,
                  builder: (context) => AlertDialog(
                    title: const Text('Keluar'),
                    content: const Text('Apakah Anda yakin ingin keluar?'),
                    actions: [
                      TextButton(
                        onPressed: () => Navigator.pop(context, false),
                        child: const Text('Batal'),
                      ),
                      TextButton(
                        onPressed: () => Navigator.pop(context, true),
                        child: const Text('Keluar', style: TextStyle(color: Colors.redAccent)),
                      ),
                    ],
                  ),
                );

                if (confirm == true) {
                  if (!context.mounted) return;
                  final viewModel = context.read<ChatViewModel>();
                  await AuthService().signOut();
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
