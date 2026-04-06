import 'dart:async';

import 'package:firebase_auth/firebase_auth.dart';
import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../config/app_theme.dart';
import '../viewmodels/chat_viewmodel.dart';
import 'chat_view.dart';
import 'welcome_view.dart';

class AuthStateGate extends StatefulWidget {
  const AuthStateGate({super.key});

  @override
  State<AuthStateGate> createState() => _AuthStateGateState();
}

class _AuthStateGateState extends State<AuthStateGate> {
  String? _activeUid;
  Future<void>? _loadSessionsFuture;

  void _ensureSessionsLoaded(String uid) {
    if (_activeUid == uid && _loadSessionsFuture != null) return;
    _activeUid = uid;
    _loadSessionsFuture = context
        .read<ChatViewModel>()
        .loadUserSessions(uid)
        .timeout(const Duration(seconds: 15))
        .catchError((_) {});
  }

  @override
  Widget build(BuildContext context) {
    return StreamBuilder<User?>(
      stream: FirebaseAuth.instance.idTokenChanges(),
      builder: (context, snapshot) {
        if (snapshot.connectionState == ConnectionState.waiting) {
          return const _AuthLoadingView();
        }

        final user = snapshot.data;
        if (user == null) {
          _activeUid = null;
          _loadSessionsFuture = null;
          return const WelcomeView();
        }

        _ensureSessionsLoaded(user.uid);

        return FutureBuilder<void>(
          future: _loadSessionsFuture,
          builder: (context, sessionSnapshot) {
            if (sessionSnapshot.connectionState == ConnectionState.waiting) {
              return const _AuthLoadingView();
            }
            return const ChatView();
          },
        );
      },
    );
  }
}

class _AuthLoadingView extends StatelessWidget {
  const _AuthLoadingView();

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: AppColors.backgroundDark,
      body: const Center(
        child: CircularProgressIndicator(
          color: AppColors.primary,
          strokeWidth: 3,
        ),
      ),
    );
  }
}
