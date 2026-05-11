class AppMessages {
  static const appName = "Qur'an RAG";

  static const genericError = 'Terjadi kesalahan. Silakan coba lagi.';
  static const genericShortError = 'Terjadi kesalahan.';
  static const reloginAction = 'Login Ulang';

  static const sessionTitleNew = 'Obrolan Baru';
  static const sessionBudgetExceeded =
      'Sesi obrolan ini sudah mencapai batas kapasitas agar percakapan tetap stabil. '
      'Silakan lanjutkan dengan membuat sesi obrolan baru.';

  static const loginExpired = 'Sesi login telah berakhir. Silakan login ulang.';
  static const googleSignInCancelledOrFailed =
      'Login Google dibatalkan atau gagal.';
  static const googleSignInTimeout = 'Login Google timeout. Coba lagi.';
  static const googleSignInFailed = 'Login Google gagal. Silakan coba lagi.';
  static const googleSignInWebUnsupported =
      'Login Google melalui tombol kustom belum didukung pada web. Gunakan mode custom token untuk pengujian integrasi.';
  static const rateLimitExceeded =
      'Terlalu banyak permintaan. Tunggu sebentar lalu coba lagi.';
  static const invalidRequestFallback =
      'Format permintaan tidak valid. Periksa pertanyaan Anda lalu coba lagi.';
  static const invalidStreamResponse = 'Respons server tidak valid.';
  static const connectionFailed =
      'Koneksi gagal. Periksa koneksi internet Anda.';
  static const timeout =
      'Server membutuhkan waktu terlalu lama untuk merespons. Silakan coba lagi.';
  static const unexpectedError =
      'Maaf, terjadi kesalahan yang tidak terduga. Silakan coba lagi.';
  static const serviceUnavailable =
      'Server mengalami gangguan. Silakan coba lagi nanti.';
  static const responseStopped = 'Respons dihentikan.';

  static const copiedText = 'Teks berhasil disalin.';

  static const askHint = "Tanyakan ayat, surah, atau tema Al-Qur'an";
  static const datasetDisclaimer =
      "Jawaban dihasilkan dari dataset Al-Qur'an LPMQ Kemenag.";

  static const deletePromptTitle = 'Hapus Pertanyaan?';
  static const deletePromptContent =
      'Pertanyaan ini dan jawaban AI setelahnya akan dihapus.';
  static const deleteAiAnswerTitle = 'Hapus Jawaban AI?';
  static const deleteAiAnswerContent =
      'Jawaban AI ini akan dihapus dari percakapan.';

  static const actionCancel = 'Batal';
  static const actionDelete = 'Hapus';
  static const actionSave = 'Simpan';
  static const actionCopy = 'Salin';
  static const actionShare = 'Bagikan';
  static const actionRegenerate = 'Jawab Ulang';
  static const actionClose = 'Tutup';

  static const searchConversationHint = 'Telusuri percakapan...';
  static const renameConversationTitle = 'Ganti Nama';
  static const renameConversationHint = 'Masukkan judul baru';
  static const deleteConversationTitle = 'Hapus Percakapan';
  static const deleteConversationContent =
      'Percakapan ini akan dihapus secara permanen dan tidak bisa dikembalikan. Lanjutkan?';
  static const noConversationYet =
      'Belum ada percakapan.\nKetuk "Obrolan Baru" untuk memulai.';

  static const userProfileTitle = 'Profil Pengguna';
  static const defaultUserName = 'Pengguna';
  static const logoutAccountTitle = 'Keluar dari Akun';
  static const logoutDialogTitle = 'Keluar';
  static const logoutDialogContent =
      'Apakah Anda yakin ingin keluar dari akun ini?';

  static String serverStatusError(int statusCode) =>
      'Server mengalami gangguan ($statusCode). Silakan coba lagi nanti.';

  static String minimumQuestionLength(int minLength) =>
      'Pertanyaan terlalu pendek. Minimal $minLength karakter.';

  static String maximumQuestionLength(int maxLength) =>
      'Pertanyaan terlalu panjang. Maksimal $maxLength karakter.';

  static String referenceSheetTitle(int count) => 'Referensi Ayat ($count)';

  static String referenceButtonLabel(int count) =>
      count == 1 ? 'Lihat Referensi (1)' : 'Lihat Referensi ($count)';

  static bool looksLikeRejectionMessage(String text) {
    final normalized = text.toLowerCase();
    const markers = <String>[
      'afwan (mohon maaf), saya belum menemukan rujukan ayat yang cukup',
      'afwan (mohon maaf), pertanyaan ini berada di luar fokus pembahasan al-qur\'an',
      'afwan (mohon maaf), saya membutuhkan konteks yang lebih spesifik',
      'afwan (mohon maaf), saya membutuhkan nama surah terlebih dahulu',
      'afwan (mohon maaf), saya tidak dapat membantu pertanyaan',
      'saya belum menemukan metadata yang cukup',
    ];
    return markers.any(normalized.contains);
  }
}
