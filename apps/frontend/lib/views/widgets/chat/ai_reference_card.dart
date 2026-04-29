import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';
import '../../../config/app_theme.dart';
import '../../../models/message_model.dart';

/// Tombol referensi ringkas yang membuka popup modal berisi daftar rujukan.
/// Timeline chat tetap ringan karena detail ayat ditampilkan di modal.
class AiReferencePopupButton extends StatelessWidget {
  const AiReferencePopupButton({super.key, required this.references});

  final List<VerseReference> references;

  void _showReferencePopup(BuildContext context) {
    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      backgroundColor: Colors.transparent,
      builder: (ctx) {
        final isDark = Theme.of(ctx).brightness == Brightness.dark;
        return DraggableScrollableSheet(
          expand: false,
          initialChildSize: 0.62,
          minChildSize: 0.45,
          maxChildSize: 0.9,
          builder: (context, controller) {
            return Container(
              decoration: BoxDecoration(
                color: isDark ? AppColors.surfaceDark : Colors.white,
                borderRadius: const BorderRadius.vertical(top: Radius.circular(20)),
                border: Border.all(
                  color: AppColors.primary.withValues(alpha: 0.18),
                ),
              ),
              child: Column(
                children: [
                  const SizedBox(height: 10),
                  Container(
                    width: 44,
                    height: 4,
                    decoration: BoxDecoration(
                      color: AppColors.gray400.withValues(alpha: 0.8),
                      borderRadius: BorderRadius.circular(8),
                    ),
                  ),
                  Padding(
                    padding: const EdgeInsets.fromLTRB(16, 12, 10, 8),
                    child: Row(
                      children: [
                        Icon(
                          Icons.menu_book_rounded,
                          size: 20,
                          color: AppColors.primary.withValues(alpha: 0.95),
                        ),
                        const SizedBox(width: 8),
                        Expanded(
                          child: Text(
                            'Referensi Ayat (${references.length})',
                            style: GoogleFonts.roboto(
                              fontSize: 16,
                              fontWeight: FontWeight.w700,
                              color: isDark ? AppColors.textLight : AppColors.textDark,
                            ),
                          ),
                        ),
                        IconButton(
                          tooltip: 'Tutup',
                          onPressed: () => Navigator.of(ctx).pop(),
                          icon: const Icon(Icons.close),
                        ),
                      ],
                    ),
                  ),
                  const Divider(height: 1),
                  Expanded(
                    child: ListView.separated(
                      controller: controller,
                      padding: const EdgeInsets.fromLTRB(14, 12, 14, 20),
                      itemCount: references.length,
                      separatorBuilder: (_, __) => const SizedBox(height: 10),
                      itemBuilder: (context, index) {
                        return _ReferenceDetailTile(reference: references[index]);
                      },
                    ),
                  ),
                ],
              ),
            );
          },
        );
      },
    );
  }

  @override
  Widget build(BuildContext context) {
    final isDark = Theme.of(context).brightness == Brightness.dark;
    final label = references.length == 1
        ? 'Lihat Referensi (1)'
        : 'Lihat Referensi (${references.length})';

    return Padding(
      padding: const EdgeInsets.only(top: 10),
      child: Align(
        alignment: Alignment.centerLeft,
        child: OutlinedButton.icon(
          onPressed: () => _showReferencePopup(context),
          style: OutlinedButton.styleFrom(
            side: BorderSide(color: AppColors.primary.withValues(alpha: 0.45)),
            foregroundColor: AppColors.primary,
            backgroundColor: isDark
                ? AppColors.surfaceDark.withValues(alpha: 0.35)
                : AppColors.primary.withValues(alpha: 0.06),
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(10),
            ),
            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
          ),
          icon: const Icon(Icons.library_books_outlined, size: 18),
          label: Text(
            label,
            style: GoogleFonts.roboto(fontSize: 13, fontWeight: FontWeight.w600),
          ),
        ),
      ),
    );
  }
}

class _ReferenceDetailTile extends StatelessWidget {
  const _ReferenceDetailTile({required this.reference});

  final VerseReference reference;

  String _previewText(String text, {int maxChars = 240}) {
    final value = text.trim();
    if (value.length <= maxChars) return value;
    return '${value.substring(0, maxChars).trimRight()}...';
  }

  Widget _buildMetaChip(BuildContext context, String label, String value) {
    final isDark = Theme.of(context).brightness == Brightness.dark;
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Text(
          '$label: ',
          style: GoogleFonts.roboto(
            fontSize: 11,
            fontWeight: FontWeight.w600,
            color: isDark ? AppColors.gray400 : AppColors.gray500,
          ),
        ),
        Text(
          value,
          style: GoogleFonts.roboto(
            fontSize: 11,
            fontWeight: FontWeight.w500,
            color: isDark ? Colors.white70 : AppColors.textDark,
          ),
        ),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    final isDark = Theme.of(context).brightness == Brightness.dark;
    final label = reference.surahName.isNotEmpty
        ? 'Surah ${reference.surahName}:${reference.ayatNumber}'
        : 'Ayat ${reference.ayatNumber}';

    return Container(
      decoration: BoxDecoration(
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: AppColors.primary.withValues(alpha: 0.2)),
        color: isDark
            ? AppColors.surfaceDark.withValues(alpha: 0.7)
            : AppColors.primary.withValues(alpha: 0.03),
      ),
      child: ExpansionTile(
        tilePadding: const EdgeInsets.symmetric(horizontal: 12, vertical: 4),
        childrenPadding: const EdgeInsets.fromLTRB(14, 0, 14, 14),
        collapsedIconColor: AppColors.primary,
        iconColor: AppColors.primary,
        title: Text(
          label,
          style: GoogleFonts.roboto(
            fontSize: 14,
            fontWeight: FontWeight.w700,
            color: AppColors.primary,
          ),
        ),
        subtitle: reference.translation.isNotEmpty
            ? Text(
                _previewText(reference.translation, maxChars: 110),
                maxLines: 2,
                overflow: TextOverflow.ellipsis,
                style: GoogleFonts.roboto(
                  fontSize: 12,
                  height: 1.4,
                  color: isDark ? AppColors.gray400 : AppColors.gray500,
                ),
              )
            : null,
        children: [
          // Metadata Lengkap
          Container(
            width: double.infinity,
            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
            margin: const EdgeInsets.only(bottom: 12),
            decoration: BoxDecoration(
              color: isDark ? AppColors.surfaceDark.withValues(alpha: 0.5) : Colors.grey.withValues(alpha: 0.05),
              borderRadius: BorderRadius.circular(8),
              border: Border.all(color: AppColors.primary.withValues(alpha: 0.1)),
            ),
            child: Wrap(
              spacing: 12,
              runSpacing: 6,
              children: [
                if (reference.nomorSurah > 0)
                  _buildMetaChip(context, 'Surah Ke', '${reference.nomorSurah}'),
                if (reference.juz > 0)
                  _buildMetaChip(context, 'Juz', '${reference.juz}'),
                if (reference.halaman > 0)
                  _buildMetaChip(context, 'Halaman', '${reference.halaman}'),
                if (reference.kategoriSurah.isNotEmpty)
                  _buildMetaChip(context, 'Kategori', reference.kategoriSurah),
                if (reference.artiSurah.isNotEmpty)
                  _buildMetaChip(context, 'Arti', reference.artiSurah),
              ],
            ),
          ),
          if (reference.arabicText.isNotEmpty) ...[
            Container(
              width: double.infinity,
              padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
              decoration: BoxDecoration(
                color: isDark
                    ? AppColors.primary.withValues(alpha: 0.08)
                    : AppColors.primary.withValues(alpha: 0.05),
                borderRadius: BorderRadius.circular(8),
              ),
              child: Directionality(
                textDirection: TextDirection.rtl,
                child: Text(
                  reference.arabicText,
                  textAlign: TextAlign.right,
                  style: GoogleFonts.amiri(
                    fontSize: 24,
                    fontWeight: FontWeight.w700,
                    height: 2.0,
                    letterSpacing: 0.4,
                    color: isDark ? Colors.white : AppColors.textDark,
                  ),
                ),
              ),
            ),
            const SizedBox(height: 10),
          ],
          if (reference.transliteration.isNotEmpty) ...[
            Text(
              reference.transliteration,
              style: GoogleFonts.roboto(
                fontSize: 13,
                fontStyle: FontStyle.italic,
                height: 1.45,
                color: isDark ? AppColors.sageLight : AppColors.sageMuted,
              ),
            ),
            const SizedBox(height: 8),
          ],
          if (reference.translation.isNotEmpty) ...[
            Text(
              '"${reference.translation}"',
              style: GoogleFonts.roboto(
                fontSize: 13,
                fontStyle: FontStyle.italic,
                height: 1.5,
                color: isDark ? const Color(0xFF92C9B7) : AppColors.textMuted,
              ),
            ),
            const SizedBox(height: 10),
          ],
          if (reference.tafsirWajiz.isNotEmpty) ...[
            Text(
              'Tafsir Wajiz',
              style: GoogleFonts.roboto(
                fontSize: 12,
                fontWeight: FontWeight.w700,
                color: AppColors.primary,
              ),
            ),
            const SizedBox(height: 4),
            Text(
              reference.tafsirWajiz,
              style: GoogleFonts.roboto(
                fontSize: 12,
                height: 1.45,
                color: isDark ? Colors.white70 : AppColors.textMuted,
              ),
            ),
            const SizedBox(height: 8),
          ],
          if (reference.tafsirTahlili.isNotEmpty) ...[
            Text(
              'Tafsir Tahlili',
              style: GoogleFonts.roboto(
                fontSize: 12,
                fontWeight: FontWeight.w700,
                color: AppColors.primary,
              ),
            ),
            const SizedBox(height: 4),
            Text(
              reference.tafsirTahlili,
              style: GoogleFonts.roboto(
                fontSize: 12,
                height: 1.5,
                color: isDark ? Colors.white70 : AppColors.textMuted,
              ),
            ),
          ],
          if (reference.catatanKaki.isNotEmpty) ...[
            const SizedBox(height: 12),
            Container(
              width: double.infinity,
              padding: const EdgeInsets.all(10),
              decoration: BoxDecoration(
                color: isDark ? const Color(0xFF2A2A2A) : const Color(0xFFF9F9F9),
                border: Border(left: BorderSide(color: AppColors.primary, width: 3)),
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'Catatan Kaki',
                    style: GoogleFonts.roboto(
                      fontSize: 11,
                      fontWeight: FontWeight.w700,
                      color: AppColors.primary,
                    ),
                  ),
                  const SizedBox(height: 4),
                  Text(
                    reference.catatanKaki,
                    style: GoogleFonts.roboto(
                      fontSize: 11,
                      fontStyle: FontStyle.italic,
                      height: 1.4,
                      color: isDark ? AppColors.gray400 : AppColors.gray600,
                    ),
                  ),
                ],
              ),
            ),
          ],
        ],
      ),
    );
  }
}
