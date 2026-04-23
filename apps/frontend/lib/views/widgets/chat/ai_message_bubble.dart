import 'package:flutter/material.dart';
import 'package:flutter_markdown/flutter_markdown.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:url_launcher/url_launcher.dart';
import '../../../config/app_theme.dart';
import '../../../models/message_model.dart';
import 'ai_reference_card.dart';
import 'message_action_chips.dart';

// bubble pesan AI, rata kiri dengan avatar dan referensi ayat
class AiMessageBubble extends StatelessWidget {
  const AiMessageBubble({
    super.key,
    required this.message,
    this.isLastAiMessage = false,
    this.onRegenerate,
    this.onDelete,
  });

  final MessageModel message;

  // apakah ini pesan AI terakhir di percakapan
  final bool isLastAiMessage;

  // callback regenerate (hanya muncul di pesan AI terakhir)
  final VoidCallback? onRegenerate;

  // callback hapus pesan
  final VoidCallback? onDelete;

  String get _timeLabel {
    final h = message.timestamp.hour.toString().padLeft(2, '0');
    final m = message.timestamp.minute.toString().padLeft(2, '0');
    return '$h:$m';
  }

  bool _isRejectionLikeMessage(String text) {
    final normalized = text.toLowerCase();
    return normalized.contains('tidak menemukan ayat al-qur\'an yang cukup relevan') ||
        normalized.contains('sistem belum memiliki data ayat') ||
        normalized.contains('saya tidak menemukan jawaban pasti untuk pertanyaan anda');
  }

  String _normalizeReferenceSection(String text) {
    var normalized = text.trim();

    normalized = normalized.replaceAllMapped(
      RegExp(r'\*\*rujukan\s+ayat\s*:\*\*', caseSensitive: false),
      (_) => '**Rujukan ayat:**',
    );

    normalized = normalized.replaceAllMapped(
      RegExp(r'(?<!\*)\bRujukan\s+ayat\s*:', caseSensitive: false),
      (_) => '**Rujukan ayat:**',
    );

    normalized = normalized.replaceAllMapped(
      RegExp(r'\s*\*\*Rujukan ayat:\*\*\s*'),
      (_) => '\n\n**Rujukan ayat:**\n',
    );

    normalized = normalized.replaceAll(RegExp(r'\n{3,}'), '\n\n');
    return normalized.trim();
  }

  String _stripInlineReferenceSection(String text) {
    final referenceBlock = RegExp(
      r'(?:^|\n)\s*(?:\*\*\s*)?rujukan\s+ayat\s*:?(?:\s*\*\*)?\s*(?:\n|$)[\s\S]*$',
      caseSensitive: false,
    );
    return text.replaceFirst(referenceBlock, '').trim();
  }

  @override
  Widget build(BuildContext context) {
    final isDark = Theme.of(context).brightness == Brightness.dark;
    final normalizedText = _normalizeReferenceSection(message.text);
    final hasReferenceCards = message.verseReferences != null &&
        message.verseReferences!.isNotEmpty &&
        !_isRejectionLikeMessage(message.text);
    final displayText = hasReferenceCards
        ? _stripInlineReferenceSection(normalizedText)
        : normalizedText;
    final followUpText = message.followUp.trim();

    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 12),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          // avatar AI
          _buildAvatar(),
          const SizedBox(width: 12),
          // kolom konten
          Flexible(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                // header: nama AI + waktu
                Padding(
                  padding: const EdgeInsets.only(bottom: 6),
                  child: Row(
                    children: [
                      Text(
                        'Qur\'an RAG',
                        style: GoogleFonts.roboto(
                          fontSize: 14,
                          fontWeight: FontWeight.w600,
                          color: isDark
                              ? AppColors.textLight
                              : AppColors.textDark,
                        ),
                      ),
                      const SizedBox(width: 8),
                      Text(
                        _timeLabel,
                        style: GoogleFonts.roboto(
                          fontSize: 12,
                          color: isDark ? AppColors.gray400 : AppColors.gray500,
                        ),
                      ),
                    ],
                  ),
                ),
                // bubble pesan
                Container(
                  padding:
                      const EdgeInsets.symmetric(horizontal: 20, vertical: 16),
                  decoration: BoxDecoration(
                    color: isDark
                        ? AppColors.bubbleAi
                        : AppColors.primary.withValues(alpha: 0.10),
                    borderRadius: const BorderRadius.only(
                      topLeft: Radius.circular(4),
                      topRight: Radius.circular(16),
                      bottomLeft: Radius.circular(16),
                      bottomRight: Radius.circular(16),
                    ),
                  ),
                  child: MarkdownBody(
                    data: displayText,
                    selectable: true,
                    styleSheet: MarkdownStyleSheet(
                      p: GoogleFonts.roboto(
                        fontSize: 16,
                        fontWeight: FontWeight.w400,
                        height: 1.7,
                        color: isDark ? AppColors.textLight : AppColors.textDark,
                      ),
                      strong: GoogleFonts.roboto(
                        fontSize: 16,
                        fontWeight: FontWeight.w700,
                        height: 1.7,
                        color: isDark ? AppColors.textLight : AppColors.textDark,
                      ),
                      em: GoogleFonts.roboto(
                        fontSize: 16,
                        fontWeight: FontWeight.w400,
                        fontStyle: FontStyle.italic,
                        height: 1.7,
                        color: isDark ? AppColors.textLight : AppColors.textDark,
                      ),
                      h1: GoogleFonts.roboto(
                        fontSize: 22,
                        fontWeight: FontWeight.w700,
                        height: 1.4,
                        color: AppColors.primary,
                      ),
                      h2: GoogleFonts.roboto(
                        fontSize: 20,
                        fontWeight: FontWeight.w700,
                        height: 1.4,
                        color: AppColors.primary,
                      ),
                      h3: GoogleFonts.roboto(
                        fontSize: 18,
                        fontWeight: FontWeight.w600,
                        height: 1.4,
                        color: AppColors.primary,
                      ),
                      listBullet: GoogleFonts.roboto(
                        fontSize: 16,
                        height: 1.5,
                        color: isDark ? AppColors.textLight : AppColors.textDark,
                      ),
                      blockquote: GoogleFonts.roboto(
                        fontSize: 16,
                        height: 1.7,
                        fontStyle: FontStyle.italic,
                        color: isDark ? AppColors.gray400 : AppColors.gray600,
                      ),
                      code: GoogleFonts.sourceCodePro(
                        fontSize: 14,
                        color: AppColors.primary,
                        backgroundColor: isDark
                            ? Colors.white.withValues(alpha: 0.08)
                            : AppColors.primary.withValues(alpha: 0.08),
                      ),
                      codeblockDecoration: BoxDecoration(
                        color: isDark
                            ? Colors.white.withValues(alpha: 0.06)
                            : AppColors.primary.withValues(alpha: 0.06),
                        borderRadius: BorderRadius.circular(8),
                      ),
                      blockquoteDecoration: BoxDecoration(
                        border: Border(
                          left: BorderSide(
                            color: AppColors.primary.withValues(alpha: 0.40),
                            width: 3,
                          ),
                        ),
                      ),
                      blockquotePadding: const EdgeInsets.only(left: 12, top: 4, bottom: 4),
                    ),
                    onTapLink: (text, href, title) {
                      if (href != null) {
                        launchUrl(Uri.parse(href), mode: LaunchMode.externalApplication);
                      }
                    },
                  ),
                ),
                // kartu referensi
                if (hasReferenceCards)
                  AiReferencePopupButton(
                    references: message.verseReferences!,
                  ),
                if (followUpText.isNotEmpty)
                  Padding(
                    padding: const EdgeInsets.only(top: 10),
                    child: Container(
                      width: double.infinity,
                      padding: const EdgeInsets.symmetric(
                        horizontal: 14,
                        vertical: 12,
                      ),
                      decoration: BoxDecoration(
                        color: isDark
                            ? AppColors.primary.withValues(alpha: 0.12)
                            : AppColors.primary.withValues(alpha: 0.08),
                        borderRadius: BorderRadius.circular(10),
                        border: Border.all(
                          color: AppColors.primary.withValues(alpha: 0.28),
                        ),
                      ),
                      child: Row(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          const Padding(
                            padding: EdgeInsets.only(top: 2),
                            child: Icon(
                              Icons.forum_outlined,
                              size: 16,
                              color: AppColors.primary,
                            ),
                          ),
                          const SizedBox(width: 8),
                          Expanded(
                            child: Text(
                              followUpText,
                              style: GoogleFonts.roboto(
                                fontSize: 14,
                                fontWeight: FontWeight.w500,
                                height: 1.45,
                                color: isDark
                                    ? AppColors.textLight
                                    : AppColors.textDark,
                              ),
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                // tombol aksi
                MessageActionChips(
                  messageText: followUpText.isNotEmpty
                      ? '${message.text}\n\n$followUpText'
                      : message.text,
                  messageId: message.id,
                  onRegenerate: isLastAiMessage ? onRegenerate : null,
                  onDelete: onDelete,
                ),
              ],
            ),
          ),
          const SizedBox(width: 16), // margin kanan
        ],
      ),
    );
  }

  Widget _buildAvatar() {
    return Container(
      width: 32,
      height: 32,
      decoration: BoxDecoration(
        shape: BoxShape.circle,
        color: AppColors.primary.withValues(alpha: 0.20),
      ),
      child: const Icon(
        Icons.auto_awesome,
        size: 20,
        color: AppColors.primary,
      ),
    );
  }
}
