import 'package:firebase_auth/firebase_auth.dart';
import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../viewmodels/chat_viewmodel.dart';
import 'firestore_service.dart';

class AuthFlowService {
  const AuthFlowService();

  Future<void> syncUserProfile({
    required FirestoreService firestoreService,
    required Duration timeout,
  }) async {
    final user = FirebaseAuth.instance.currentUser;
    if (user == null) return;

    try {
      await firestoreService.saveUserProfile(user).timeout(timeout);
    } catch (_) {}
  }

  Future<void> navigateToChatIfAuthenticated({
    required BuildContext context,
    required Duration timeout,
    bool clearStack = true,
  }) async {
    final user = FirebaseAuth.instance.currentUser;
    if (user == null || !context.mounted) return;

    try {
      await context.read<ChatViewModel>().loadUserSessions(user.uid).timeout(
            timeout,
          );
    } catch (_) {}

    if (!context.mounted) return;
    if (clearStack) {
      Navigator.pushNamedAndRemoveUntil(context, '/chat', (route) => false);
    } else {
      Navigator.pushReplacementNamed(context, '/chat');
    }
  }

  Future<void> completePostAuthFlow({
    required BuildContext context,
    required FirestoreService firestoreService,
    required Duration timeout,
  }) async {
    await syncUserProfile(
      firestoreService: firestoreService,
      timeout: timeout,
    );
    if (!context.mounted) return;
    await navigateToChatIfAuthenticated(
      context: context,
      timeout: timeout,
      clearStack: true,
    );
  }
}
