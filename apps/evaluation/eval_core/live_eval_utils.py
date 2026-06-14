"""Util bersama untuk evaluasi live endpoint RAGAS.

WHY:
- Menghindari duplikasi logika parse SSE, retry policy, dan formatting context
  antara full runner dan quick runner.
"""

from __future__ import annotations

import json
import random
import time
from email.utils import parsedate_to_datetime
from typing import Any

import httpx


def clip_text(text: str, max_chars: int) -> str:
    """
    Memotong string teks jika panjangnya melebihi batas karakter maksimum dan menambahkan akhiran elipsis (...).
    Tujuan: Digunakan secara internal untuk mencegah terjadinya pembengkakan ukuran token teks rujukan saat dikonversi menjadi format konteks RAGAS.
    """
    value = (text or "").strip()
    if len(value) <= max_chars:
        return value
    return value[:max_chars].rstrip() + "..."


def parse_sse_payload(raw_text: str) -> dict[str, Any]:
    """
    Melakukan parsing payload mentah dari stream Server-Sent Events (SSE) pada endpoint `/api/ask/stream` menjadi objek dictionary final.
    Tujuan: Menyusun kepingan buffer token teks jawaban, array referensi dokumen, dan skor tertinggi secara realtime selama proses streaming berlangsung.
    """
    answer_buffer = ""
    references: list[dict[str, Any]] = []
    top_score = 0.0

    for line in raw_text.splitlines():
        # Memastikan baris teks diawali dengan penanda format data SSE yang valid
        if not line.startswith("data:"):
            continue

        payload = line[5:].strip()
        if not payload:
            continue

        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            continue

        etype = str(event.get("type", ""))
        # Langkah 1: Ekstraksi metadata referensi ayat dan skor tertinggi dari event bertipe 'referensi'
        if etype == "referensi":
            references = event.get("referensi", []) or []
            top_score = float(event.get("skor_tertinggi", 0.0) or 0.0)
        # Langkah 2: Akumulasi potongan token kata teks jawaban dari event bertipe 'token'
        elif etype == "token":
            answer_buffer += str(event.get("content", ""))
        # Langkah 3: Jika event bertipe 'complete', kembalikan dictionary final terstruktur secara utuh
        elif etype == "complete":
            response = event.get("response", {}) or {}
            return {
                "jawaban_llm": response.get("jawaban_llm", answer_buffer),
                "referensi": response.get("referensi", references),
                "skor_tertinggi": response.get("skor_tertinggi", top_score),
            }

    # Mekanisme fallback jika koneksi stream terputus sebelum event 'complete' sempat terkirim
    return {
        "jawaban_llm": answer_buffer,
        "referensi": references,
        "skor_tertinggi": top_score,
    }


def is_retryable_status(status_code: int) -> bool:
    """
    Menentukan apakah kode status HTTP yang diterima termasuk dalam kategori error sementara (transient error) yang layak dicoba kembali.
    Tujuan: Melindungi pipeline evaluasi dari gangguan intermiten jaringan seperti batas waktu tunggu habis (408), *rate limit* (429), atau server sibuk (5xx).
    """
    return status_code in {408, 409, 425, 429, 500, 502, 503, 504}


def parse_retry_after_seconds(value: str | None) -> float | None:
    """
    Mengekstrak dan mengonversi nilai header HTTP `Retry-After` menjadi satuan detik numerik float.
    Tujuan: Mendukung dua format standar spesifikasi header HTTP, yaitu penulisan bilangan bulat detik langsung maupun format string waktu absolut RFC 2822.
    """
    if not value:
        return None
    raw = value.strip()
    if not raw:
        return None
    if raw.isdigit():
        return max(0.0, float(raw))
    try:
        # Melakukan parsing string penanggalan absolut menjadi objek datetime berzona waktu aman
        dt = parsedate_to_datetime(raw)
        return max(0.0, dt.timestamp() - time.time())
    except Exception:
        return None


def compute_backoff_delay(
    attempt_index: int,
    *,
    base_delay_seconds: float,
    max_delay_seconds: float,
    jitter_seconds: float,
    honor_retry_after: bool = True,
    retry_after_seconds: float | None = None,
) -> float:
    """
    Menghitung durasi jeda waktu tunggu (delay) percobaan ulang menggunakan kombinasi algoritma Exponential Backoff dan Full Jitter.
    Tujuan: Mengatur ritme pengiriman request ulang secara cerdas, dengan memprioritaskan instruksi penundaan resmi dari server (`Retry-After`) jika diaktifkan.
    """
    base = max(0.1, float(base_delay_seconds))
    max_delay = max(base, float(max_delay_seconds))
    jitter = max(0.0, float(jitter_seconds))

    # Langkah 1: Jika header Retry-After terdeteksi aktif, gunakan nilai tersebut dengan pembatasan batas atas max_delay
    if honor_retry_after and retry_after_seconds is not None and retry_after_seconds > 0:
        bounded_retry_after = min(max_delay, retry_after_seconds)
        return bounded_retry_after + (random.uniform(0.0, jitter) if jitter > 0 else 0.0)

    # Langkah 2: Skema kalkulasi standar Exponential Backoff matematika $base \times 2^{attempt}$
    delay = min(max_delay, base * (2 ** max(0, attempt_index)))
    return delay + (random.uniform(0.0, jitter) if jitter > 0 else 0.0)


def is_retryable_fetch_error(error: Exception, *, retryable_empty_sse: bool = True) -> bool:
    """
    Mengevaluasi exception atau kegagalan penarikan data untuk menentukan apakah pipeline diizinkan mengeksekusi operasi retry.
    Tujuan: Menangkap gangguan soket tingkat rendah dari library HTTPX serta kegagalan internal aplikasi seperti stream kosong yang tidak wajar.
    """
    if isinstance(error, (httpx.TimeoutException, httpx.TransportError)):
        return True
    if isinstance(error, httpx.HTTPStatusError):
        return is_retryable_status(error.response.status_code)
    # Menangani kondisi anomali di mana koneksi sukses terbuka namun tidak mengirimkan payload data (empty payload gate)
    if retryable_empty_sse and "empty_sse_payload" in str(error).lower():
        return True
    return False


def build_contexts_from_references(
    references: list[dict[str, Any]],
    *,
    terjemahan_chars: int,
    tafsir_wajiz_chars: int,
    tafsir_tahlili_chars: int,
    wajiz_label: str = "Tafsir Wajiz",
    tahlili_label: str = "Tafsir Tahlili",
) -> list[str]:
    """
    Mentransformasikan array referensi mentah dari payload API menjadi daftar string teks konteks linier terstruktur.
    Tujuan: Menyusun korpus teks berformat seragam (terjemahan, lokasi juz/halaman mushaf, dan segmentasi tafsir) agar siap diumpankan ke dalam metrik evaluasi RAGAS (seperti Context Precision atau Context Recall).
    """
    def _render_segment(label: str, value: str, max_chars: int) -> str:
        """Fungsi pembantu internal untuk menyusun fragmen label teks jika kapasitas karakter yang dialokasikan masih tersedia."""
        if max_chars <= 0:
            return ""
        clipped = clip_text(value or "", int(max_chars))
        if not clipped or clipped == "...":
            return ""
        return f"{label}: {clipped}"

    return [
        " ".join(
            segment for segment in [
                # Merakit baris utama penanda lokasi ayat beserta teks terjemahan resmi kemenag
                (
                    f"Surah {ref['surah']} Ayat {ref['ayat']}: "
                    f"{('Juz ' + str(ref.get('juz')) + ', ') if ref.get('juz') else ''}"
                    f"{('Halaman ' + str(ref.get('halaman')) + '. ') if ref.get('halaman') else ''}"
                    f"{clip_text(ref.get('terjemahan', ''), int(terjemahan_chars))}"
                ).strip(),
                # Merakit fragmen teks blok Tafsir Wajiz jika diminta konfigurasi
                _render_segment(
                    wajiz_label,
                    ref.get("tafsir_wajiz", ""),
                    int(tafsir_wajiz_chars),
                ),
                # Merakit fragmen teks blok Tafsir Tahlili jika diminta konfigurasi
                _render_segment(
                    tahlili_label,
                    ref.get("tafsir_tahlili", ""),
                    int(tafsir_tahlili_chars),
                ),
            ]
            if segment
        )
        for ref in references
    ]