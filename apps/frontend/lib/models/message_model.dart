
// Why: File ini mendefinisikan layer model data (Data Model Layer) untuk representasi pesan obrolan, sesi chat, dan struktur referensi ayat Al-Qur'an pada sisi klien (Flutter).
// Kegunaan & Manfaat: Menyediakan enkapsulasi kontrak objek data (DTO/Data Transfer Object), enkoder/dekoder JSON yang robust dengan jaminan null-safety, serta pemetaan tipe data asinkron dari payload backend. File ini memastikan bahwa state manajemen obrolan lokal (lokal persistence/SQLite/Hydrated BLoC) dan frontend UI selalu sinkron dengan format data RAG dari backend server.

// Referensi & Dependensi:
// - Dart Serialization: https://dart.dev/guides/libraries/library-tour#json
// - Flutter Model-View-ViewModel (MVVM) Data Layer

import '../config/app_messages.dart';

/// Representasi aktor pengirim pesan obrolan.
enum MessageSender { user, ai }

class VerseReference {
  final String surahName;
  final int nomorSurah;
  final String ayatNumber;
  final int juz;
  final int halaman;
  final String arabicText;
  final String translation;
  final String transliteration;
  final String tafsirWajiz;
  final String tafsirTahlili;
  final String kategoriSurah;
  final String artiSurah;
  final String catatanKaki;

  VerseReference({
    required this.surahName,
    this.nomorSurah = 0,
    required this.ayatNumber,
    this.juz = 0,
    this.halaman = 0,
    required this.arabicText,
    required this.translation,
    this.transliteration = '',
    this.tafsirWajiz = '',
    this.tafsirTahlili = '',
    this.kategoriSurah = '',
    this.artiSurah = '',
    this.catatanKaki = '',
  });

  /// Factory constructor untuk mengonversi dokumen JSON objek dari API menjadi instance VerseReference.
  /// Tujuan: Mengamankan parsing runtime dari potensi type-mismatch dengan menyediakan nilai default (fallback) yang aman.
  factory VerseReference.fromJson(Map<String, dynamic> json) {
    return VerseReference(
      surahName: json['surah'] ?? '',
      nomorSurah: json['nomor_surah'] ?? 0,
      // Mengonversi paksa data ayat menjadi bentuk string untuk menangani variasi format kueri (range/tunggal)
      ayatNumber: (json['ayat'] ?? '').toString(),
      juz: json['juz'] ?? 0,
      halaman: json['halaman'] ?? 0,
      arabicText: json['teks_arab'] ?? '',
      translation: json['terjemahan'] ?? '',
      transliteration: json['transliterasi'] ?? '',
      tafsirWajiz: json['tafsir_wajiz'] ?? '',
      tafsirTahlili: json['tafsir_tahlili'] ?? '',
      kategoriSurah: json['kategori_surah'] ?? '',
      artiSurah: json['arti_surah'] ?? '',
      catatanKaki: json['catatan_kaki'] ?? '',
    );
  }

  /// Mengonversi instance VerseReference menjadi representasi map JSON terstruktur.
  /// Tujuan: Digunakan saat melakukan penyimpanan lokal (local caching/session serialization).
  Map<String, dynamic> toJson() => {
    'surah': surahName,
    'nomor_surah': nomorSurah,
    'ayat': ayatNumber,
    'juz': juz,
    'halaman': halaman,
    'teks_arab': arabicText,
    'terjemahan': translation,
    'transliterasi': transliteration,
    'tafsir_wajiz': tafsirWajiz,
    'tafsir_tahlili': tafsirTahlili,
    'kategori_surah': kategoriSurah,
    'arti_surah': artiSurah,
    'catatan_kaki': catatanKaki,
  };
}

class MessageModel {
  final String id;
  final String text;
  final String followUp;
  final MessageSender sender;
  final DateTime timestamp;
  final List<VerseReference>? verseReferences;

  MessageModel({
    required this.id,
    required this.text,
    this.followUp = '',
    required this.sender,
    required this.timestamp,
    this.verseReferences,
  });

  /// Factory constructor untuk melakukan deserialisasi data pesan obrolan tunggal.
  /// Tujuan: Melakukan pemetaan string peran aktor ('ai'/'user') ke dalam bentuk Flutter strongly-typed Enum, serta mengonversi timestamp epoch milidetik menjadi objek DateTime lokal.
  factory MessageModel.fromJson(Map<String, dynamic> json) {
    return MessageModel(
      id: json['id'] ?? '',
      text: json['text'] ?? '',
      followUp: json['followUp'] ?? '',
      sender: json['sender'] == 'ai' ? MessageSender.ai : MessageSender.user,
      timestamp: json['timestamp'] != null
          ? DateTime.fromMillisecondsSinceEpoch(json['timestamp'])
          : DateTime.now(),
      // Melakukan pemetaan rekursif (nested mapping) untuk array koleksi objek rujukan ayat
      verseReferences: json['verseReferences'] != null
          ? (json['verseReferences'] as List)
                .map((v) => VerseReference.fromJson(v))
                .toList()
          : null,
    );
  }

  /// Mengonversi objek pesan ke bentuk Map JSON primitif.
  Map<String, dynamic> toJson() => {
    'id': id,
    'text': text,
    'followUp': followUp,
    'sender': sender == MessageSender.ai ? 'ai' : 'user',
    'timestamp': timestamp.millisecondsSinceEpoch,
    'verseReferences': verseReferences?.map((v) => v.toJson()).toList(),
  };
}

class ChatSession {
  final String id;
  String title;
  List<MessageModel> messages;
  final DateTime createdAt;

  ChatSession({
    required this.id,
    required this.title,
    List<MessageModel>? messages,
    required this.createdAt,
  }) : messages = messages ?? [];

  /// Factory constructor untuk memuat satu bundle sesi riwayat percakapan penuh (Chat Session Tree).
  /// Tujuan: Menyediakan struktur data log percakapan yang lengkap (termasuk komposer instansiasi pesan bertingkat) saat aplikasi memuat ulang daftar riwayat sidebar.
  factory ChatSession.fromJson(Map<String, dynamic> json) {
    return ChatSession(
      id: json['id'] ?? '',
      title: json['title'] ?? AppMessages.sessionTitleNew,
      createdAt: json['createdAt'] != null
          ? DateTime.fromMillisecondsSinceEpoch(json['createdAt'])
          : DateTime.now(),
      messages: json['messages'] != null
          ? (json['messages'] as List)
                .map((m) => MessageModel.fromJson(m))
                .toList()
          : [],
    );
  }

  /// Mengonversi seluruh riwayat sesi percakapan (termasuk list pesan tersemat) ke format JSON untuk sinkronisasi penyimpanan lokal persistent.
  Map<String, dynamic> toJson() => {
    'id': id,
    'title': title,
    'createdAt': createdAt.millisecondsSinceEpoch,
    'messages': messages.map((m) => m.toJson()).toList(),
  };
}