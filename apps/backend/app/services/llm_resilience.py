"""
Why: File ini mengelola mekanisme kendali stabilitas (resilience & rate-limiting) untuk interaksi asinkron dengan API pihak ketiga (LLM Vendor).
Kegunaan & Manfaat: Menyediakan fitur Token Bucket untuk pembatasan Request Per Minute (RPM), pembatasan konkurensi (Semaphore), serta utilitas klasifikasi error dan kalkulasi algoritma Exponential Backoff + Jitter untuk retry. File ini berfungsi sebagai pelindung (guard/middleware) guna memastikan aplikasi tidak terkena ban/rate-limit dan tetap stabil saat menghadapi kegagalan jaringan atau lonjakan request.

Referensi & Dependensi:
- Token Bucket Algorithm: https://en.wikipedia.org/wiki/Token_bucket
- Exponential Backoff and Jitter: https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/
- Asyncio Concurrency Primitives: https://docs.python.org/3/library/asyncio-sync.html
"""

import asyncio
import random
import time
from contextlib import asynccontextmanager


def is_retryable_reason(reason: str) -> bool:
    """
    Menentukan apakah kategori error yang terjadi layak/aman untuk dicoba kembali (retryable).
    Tujuan: Mencegah operasi retry pada error yang bersifat permanen (seperti salah API Key) demi menghemat kuota token dan resource server.
    """
    return reason in {"rate_limit_or_quota", "timeout", "network"}


def classify_llm_error(error: Exception) -> str:
    """
    Melakukan parsing teks pesan error dari exception LLM ke dalam kategori standar sistem.
    Tujuan: Mengubah string error yang bervariasi antar vendor (OpenAI, Gemini, Groq) menjadi token kategori tunggal untuk mempermudah pengambilan keputusan logika upstream.
    """
    message = str(error).lower()
    # Deteksi isu kuota habis atau batas kecepatan request (HTTP 429)
    if any(token in message for token in ["rate", "quota", "resource_exhausted", "429"]):
        return "rate_limit_or_quota"
    # Deteksi isu batas waktu tunggu eksekusi terlampaui
    if any(token in message for token in ["timeout", "timed out", "deadline"]):
        return "timeout"
    # Deteksi isu kredensial tidak valid atau hak akses ditolak (HTTP 401/403)
    if any(token in message for token in ["auth", "unauthorized", "forbidden", "permission", "apikey", "api key", "401", "403"]):
        return "authentication_or_permission"
    # Deteksi gangguan koneksi soket, DNS, atau kegagalan kabel jaringan
    if any(token in message for token in ["connection", "network", "dns", "socket", "unreachable"]):
        return "network"
    return "unknown"


def retry_delay_seconds(
    attempt_index: int,
    base_delay_s: float,
    max_delay_s: float,
    jitter_s: float,
) -> float:
    """
    Menghitung durasi jeda waktu tunggu (delay) sebelum melakukan percobaan ulang berikutnya.
    Tujuan: Menerapkan Exponential Backoff dikombinasikan dengan Full Jitter (acak) guna meredam efek "thundering herd problem" saat server tujuan sedang pulih.
    """
    backoff = min(
        max_delay_s,
        base_delay_s * (2 ** max(0, attempt_index)),
    )
    # Penambahan variasi acak (jitter) untuk memecah sinkronisasi request ulang yang simultan
    jitter = random.uniform(0.0, jitter_s) if jitter_s > 0 else 0.0
    return backoff + jitter


class AsyncTokenBucket:
    def __init__(self, *, rpm: int, burst: int) -> None:
        """
        Inisialisasi struktur data penampung token untuk algoritma rate limiting secara asinkron.
        Tujuan: Menentukan kapasitas maksimum penampungan token (burst) dan kecepatan pengisian ulang berdasarkan target parameter RPM.
        """
        self._rpm = max(0, int(rpm))
        self._burst = max(1, int(burst))
        self._tokens = float(self._burst)
        self._last = time.monotonic()  # Menggunakan monotonic clock yang aman dari perubahan waktu sistem
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        """
        Meminta izin penggunaan 1 slot token. Jika token habis, coroutine akan ditangguhkan hingga token terisi kembali.
        Tujuan: Memastikan laju pemanggilan API di sisi hilir tidak melewati batas ambang konfigurasi RPM yang diizinkan secara non-blocking.
        """
        if self._rpm <= 0:
            return
        refill_per_second = float(self._rpm) / 60.0
        while True:
            async with self._lock:
                now = time.monotonic()
                elapsed = max(0.0, now - self._last)
                # Skema pengisian token secara malas (lazy-refill) berdasarkan delta waktu yang terlampaui
                self._tokens = min(
                    float(self._burst),
                    self._tokens + (elapsed * refill_per_second),
                )
                self._last = now
                
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return
                # Menghitung estimasi sisa waktu tunggu yang dibutuhkan sebelum token terisi kembali
                need = (1.0 - self._tokens) / max(refill_per_second, 1e-6)
            # Menangguhkan eksekusi dalam rentang adaptif yang aman guna menghindari spin-lock yang boros CPU
            await asyncio.sleep(min(max(need, 0.02), 1.2))


class ProviderGuard:
    def __init__(self, *, rpm: int, burst: int, max_concurrency: int) -> None:
        """
        Manager komposit yang menggabungkan rate-limiting berbasis waktu (Token Bucket) dan pembatasan beban konkuren (Semaphore).
        Tujuan: Membungkus kendali stabilitas provider LLM ke dalam satu entitas tunggal yang mudah digunakan oleh layer service di atasnya.
        """
        self._bucket = AsyncTokenBucket(rpm=rpm, burst=burst)
        self._semaphore = asyncio.Semaphore(max(1, int(max_concurrency)))

    @asynccontextmanager
    async def slot(self):
        """
        Context manager asinkron untuk mengklaim hak akses eksekusi tugas dalam batasan aman.
        Tujuan: Menjamin penataan alur keluar masuk request selalu melewati gerbang Token Bucket dan Semaphore secara otomatis (menggunakan blok `async with`).
        """
        await self._bucket.acquire()
        async with self._semaphore:
            yield