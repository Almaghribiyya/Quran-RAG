# Frontend Unit Test Results

Tanggal: `2026-05-11`
Lokasi: `apps/frontend`

## 1. `nlp_service_test.dart`

Command:

```powershell
flutter test test/services/nlp_service_test.dart --no-test-assets -r expanded
```

Output:

```text
PS C:\Users\Almaghribiyya\Downloads\TA\apps\frontend> flutter test test/services/nlp_service_test.dart --no-test-assets -r expanded
00:00 +0: loading C:/Users/Almaghribiyya/Downloads/TA/apps/frontend/test/services/nlp_service_test.dart
00:00 +0: menyertakan token auth dan mem-parsing SSE jawaban
00:00 +1: mengirim riwayat percakapan dan budget sesi ke backend
00:00 +2: mengubah status 401 menjadi instruksi login ulang
00:00 +3: mengubah status 429 menjadi pesan rate limit yang ramah
00:00 +4: mengubah status 422 session budget menjadi pesan spesifik
00:00 +5: mengubah status 422 validasi top_k menjadi pesan yang jelas
00:00 +6: melempar pesan respons tidak valid bila SSE kosong
00:00 +7: mengubah SocketException menjadi pesan koneksi gagal
00:00 +8: All tests passed!
```

Ringkasan:
- Total test: `8`
- Status: `PASS`

## 2. `chat_viewmodel_test.dart`

Command:

```powershell
flutter test test/viewmodels/chat_viewmodel_test.dart --no-test-assets -r expanded
```

Output:

```text
PS C:\Users\Almaghribiyya\Downloads\TA\apps\frontend> flutter test test/viewmodels/chat_viewmodel_test.dart --no-test-assets -r expanded
00:00 +0: loading C:/Users/Almaghribiyya/Downloads/TA/apps/frontend/test/viewmodels/chat_viewmodel_test.dart
00:00 +0: (setUpAll)
00:00 +0: loadUserSessions memilih sesi kosong yang sudah ada tanpa membuat sesi baru
00:00 +1: loadUserSessions tidak menambah sesi kosong baru jika seed lokal sudah ada
00:00 +2: clearAllSessions tidak otomatis membuat sesi baru
00:00 +3: renameSession memperbarui judul sesi dan menyimpannya
00:00 +4: requestDeleteSession dan cancelDeleteSession mengelola state konfirmasi
00:00 +5: confirmDeleteSession menghapus sesi yang ditandai
00:00 +6: sendMessage sukses menambahkan pesan user dan jawaban AI beserta follow up
00:00 +7: sendMessage mengaktifkan requiresReLogin saat backend mengembalikan 401
00:00 +8: sendMessage menghentikan request yang melebihi budget sesi sebelum memanggil service
00:00 +9: editUserMessage mengaktifkan mode edit dan deleteMessage menghapus pasangan user-ai
00:00 +10: (tearDownAll)
00:00 +10: All tests passed!
```

Ringkasan:
- Total test: `10`
- Status: `PASS`

## Kesimpulan

- `NlpService` unit test: lulus seluruhnya
- `ChatViewModel` unit test: lulus seluruhnya
- Kedua file test berhasil dijalankan dengan opsi `--no-test-assets`
