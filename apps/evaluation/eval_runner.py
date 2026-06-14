"""
Why: File ini bertindak sebagai runner otomatis untuk mengeksekusi evaluasi RAGAS (Retrieval-Augmented Generation Assessment) secara live terhadap endpoint backend.
Kegunaan & Manfaat: Menyediakan metrik kuantitatif berbasis aspek keagamaan/sains (faithfulness, answer_relevancy, context_precision) secara asinkronus (concurrency-managed), sekaligus menangani kendala preflight, retry, dan otentikasi Firebase ID token secara otomatis.

Referensi & Dependensi:
- RAGAS Evaluation Framework: https://docs.ragas.io/en/latest/
- HTTPX Async Client: https://www.python-httpx.org/async/
- Firebase Admin SDK for Custom Token Authentication
"""

import asyncio
import json
import logging
import math
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import httpx

# Injeksi path direktori secara dinamis untuk menjamin dependensi internal lintas modul (`apps.backend` dan `root`) dapat di-import dengan aman
ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "apps" / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval_core.constants import eval_settings
from eval_core.live_eval_utils import (
    build_contexts_from_references,
    compute_backoff_delay,
    is_retryable_fetch_error,
    is_retryable_status,
    parse_retry_after_seconds,
    parse_sse_payload,
)
from eval_core.pipeline import RagasEvaluator

# Graceful import untuk Firebase Admin SDK agar runner tidak crash jika modul opsional ini tidak diinstal di runtime environment tertentu
try:
    import firebase_admin
    from firebase_admin import auth, credentials
except Exception:
    firebase_admin = None
    auth = None
    credentials = None

# Konfigurasi logging terpusat untuk visualisasi penjejakan proses integrasi secara riil
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("EvalRunner")

# Konstanta Pengendali Evaluasi
BACKEND_FALLBACK_MARKER = "mesin penalaran ai kami sedang mengalami gangguan"
REQUIRED_CORE_RAGAS_INTENTS = {
    "ask_tema",
    "ask_ayat_spesifik",
    "ask_tafsir_surah",
    "ask_kisah",
    "ask_quran_metadata",
}
CORE_INTENT_PRIORITY = (
    "ask_tema",
    "ask_ayat_spesifik",
    "ask_tafsir_surah",
    "ask_quran_metadata",
    "ask_kisah",
)

# Nilai default konfigurasi integrasi pembatasan beban kerja (throttling & guard-rails)
INTEGRATION_CASE_LIMIT_DEFAULT = 6
INTEGRATION_CONCURRENCY_DEFAULT = 2
INTEGRATION_TIMEOUT_SECONDS_DEFAULT = 30.0
INTEGRATION_FETCH_RETRY_ATTEMPTS = 2
INTEGRATION_FETCH_BACKOFF_MAX_SECONDS = 2.0
INTEGRATION_MIN_SUCCESS_RATIO = 0.8
INTEGRATION_MIN_CONTEXT_RATIO = 0.7


# 1. UTALITAS PEMBANTU & PARSING LINGKUNGAN (ENV RESOLVERS)

def _estimate_tokens_from_chars(total_chars: int) -> int:
    """
    Mengestimasi jumlah token berdasarkan kalkulasi kasar panjang karakter (rasio 1 token ~ 4 karakter).
    Tujuan: Digunakan sebagai data bayangan (fallback tokens helper) jika client tidak mengirimkan total token riil.
    """
    return max(0, math.ceil(max(0, total_chars) / 4))


def _safe_int_from_env(name: str, default: int) -> int:
    """
    Membaca variabel lingkungan (environment variable) tipe integer secara aman dengan penanganan eror jika format salah.
    Tujuan: Menjamin kestabilan runner dari kegagalan ValueError akibat salah konfigurasi sistem eksternal.
    """
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("Invalid integer env %s=%s, fallback=%d", name, raw, default)
        return default


def _safe_float_from_env(name: str, default: float) -> float:
    """
    Membaca variabel lingkungan (environment variable) tipe float secara aman.
    Tujuan: Melindungi parameter desimal (seperti batas waktu/timeout) agar selalu memiliki nilai fallback operasional.
    """
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Invalid float env %s=%s, fallback=%.2f", name, raw, default)
        return default


# 2. SEKTOR SUBSISTEM OTENTIKASI & SECURITY SECURITY GUARD

def _get_firebase_api_key() -> str:
    """
    Mengekstrak Firebase Web API Key langsung dari file dart opsi konfigurasi frontend menggunakan Regex.
    Tujuan: Menghindari hardcoded rahasia (secret leaks) di repositori dengan membaca berkas konfigurasi tunggal yang valid.
    """
    options_file = ROOT_DIR / "apps" / "frontend" / "lib" / "firebase_options.dart"
    content = options_file.read_text(encoding="utf-8")
    import re

    match = re.search(
        r"static const FirebaseOptions windows = FirebaseOptions\([\s\S]*?apiKey:\s*'([^']+)'",
        content,
    )
    if not match:
        raise RuntimeError("Firebase API key tidak ditemukan di firebase_options.dart")
    return match.group(1)


def _build_id_token_from_service_account() -> str:
    """
    Menukarkan Service Account SDK dengan ID Token Firebase resmi melalui Identity Toolkit API Google.
    Tujuan: Mengotomatisasi siklus pembuatan kredensial bypass keamanan (Bearer Auth) untuk kebutuhan otentikasi bot evaluasi internal.
    """
    if firebase_admin is None or auth is None or credentials is None:
        raise RuntimeError("firebase_admin belum terpasang di environment evaluasi")

    cred_file = (
        ROOT_DIR
        / "apps"
        / "backend"
        / "firebase-credentials.json"
        / "qur-an-rag-firebase-adminsdk-fbsvc-0a8669c4cd.json"
    )
    if not cred_file.exists():
        raise RuntimeError(f"Credential Firebase tidak ditemukan: {cred_file}")

    if not firebase_admin._apps:
        cred = credentials.Certificate(str(cred_file))
        firebase_admin.initialize_app(cred, {"projectId": "qur-an-rag"})

    # Menghasilkan Token Kustom Berumur Pendek (Custom Token Generation)
    custom_token = auth.create_custom_token("eval-runner-user").decode("utf-8")
    api_key = _get_firebase_api_key()
    exchange_url = (
        f"https://identitytoolkit.googleapis.com/v1/accounts:signInWithCustomToken?key={api_key}"
    )
    payload = json.dumps({"token": custom_token, "returnSecureToken": True}).encode("utf-8")
    request = urllib.request.Request(
        exchange_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"Gagal exchange Firebase custom token: HTTP {error.code} - {detail}") from error

    token = body.get("idToken")
    if not token:
        raise RuntimeError("Firebase exchange berhasil tetapi idToken kosong")
    return token


def _resolve_bearer_token() -> str | None:
    """
    Menentukan token bearer terbaik, memprioritaskan variabel env sebelum melakukan fallback ke auto-generate.
    Tujuan: Mendukung fleksibilitas integrasi CI/CD (di mana token dapat diinjeksi via env secara langsung).
    """
    env_token = (os.getenv("EVAL_BEARER_TOKEN") or "").strip()
    if env_token:
        logger.info("Menggunakan bearer token dari env EVAL_BEARER_TOKEN")
        return env_token

    try:
        token = _build_id_token_from_service_account()
        logger.info("Berhasil auto-generate Firebase ID token untuk evaluasi")
        return token
    except Exception as error:
        logger.warning("Tidak bisa auto-generate token Firebase: %s", error)
        return None



# 3. FILTRASI DATASET & VALIDASI CAKUPAN METRIK (DATASET MANAGEMENT)


def _resolve_ragas_case_limit() -> int:
    """Menentukan batas kuota maksimum kasus positif yang akan diuji dari pengaturan pydantic atau env."""
    default_limit = int(eval_settings.max_positive_cases or 6)
    configured = _safe_int_from_env("EVAL_MAX_POSITIVE_CASES", default_limit)
    return default_limit if configured <= 0 else configured


def _select_integration_cases(test_cases: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    """
    Menyeleksi subset data uji berdasarkan aturan prioritas tipe intent Al-Qur'an secara seimbang.
    Tujuan: Menjamin representasi data yang adil (fair distribution) dengan mengambil variasi intent inti terlebih dahulu sebelum dipenuhi oleh data follow-up percakapan.
    """
    candidates = [
        c
        for c in test_cases
        if c.get("should_answer", True) and str(c.get("eval_mode", "ragas")).lower() == "ragas"
    ]
    ordered = sorted(candidates, key=lambda case: int(case.get("id", 0) or 0))

    if limit <= 0 or limit >= len(ordered):
        return ordered

    selected: list[Dict[str, Any]] = []
    used_ids: set[Any] = set()

    # Tahap 1: Ambil prioritas utama dari setiap kategori intent inti (Core Intent Priority Round-robin)
    for intent in CORE_INTENT_PRIORITY:
        case = next(
            (
                item
                for item in ordered
                if str(item.get("intent_target", "")).strip().lower() == intent
                and item.get("id") not in used_ids
            ),
            None,
        )
        if not case:
            continue
        selected.append(case)
        used_ids.add(case.get("id"))
        if len(selected) >= limit:
            return selected[:limit]

    # Tahap 2: Ambil kasus percakapan kontekstual/multi-turn (requires_history)
    for case in ordered:
        if case.get("id") in used_ids:
            continue
        if bool(case.get("requires_history")):
            selected.append(case)
            used_ids.add(case.get("id"))
            if len(selected) >= limit:
                return selected[:limit]

    # Tahap 3: Penuhi sisa slot kuota kosong dengan data sekuensial yang tersisa
    for case in ordered:
        if case.get("id") in used_ids:
            continue
        selected.append(case)
        if len(selected) >= limit:
            break
    return selected[:limit]


def _validate_integration_case_coverage(cases: List[Dict[str, Any]]) -> None:
    """
    Melakukan asersi (integrity check) terhadap pemenuhan kriteria variasi dataset sebelum dievaluasi oleh RAGAS.
    Tujuan: Menerapkan fail-fast mechanism; menghentikan proses sejak awal jika dataset tidak valid demi menghemat kuota token model LLM evaluator.
    """
    covered = {
        str(case.get("intent_target", "")).strip()
        for case in cases
        if str(case.get("intent_target", "")).strip()
    }
    missing = sorted(REQUIRED_CORE_RAGAS_INTENTS - covered)
    if missing:
        raise RuntimeError(
            "Mode ragas_lite belum mencakup semua intent inti. "
            f"Intent hilang: {', '.join(missing)}"
        )

    followup_total = sum(1 for case in cases if bool(case.get("requires_history")))
    if followup_total < 1:
        raise RuntimeError(
            "Mode ragas_lite wajib memuat minimal 1 kasus follow-up "
            "(requires_history=true)."
        )



# 4. OPERASI ASINKRONUS PIPELINE FETCHING (HTTP NETWORKING LAYER)


async def _wait_for_backend_ready(client: httpx.AsyncClient, bearer_token: str | None) -> None:
    """
    Memastikan endpoint /health backend merespons dengan sukses sebelum melempar deretan data uji (Readiness Preflight Check).
    Tujuan: Melindungi infrastruktur evaluasi dari kegagalan berantai akibat server target yang belum aktif sempurna.
    """
    attempts = min(3, max(1, int(eval_settings.eval_preflight_attempts)))
    base = max(0.2, float(eval_settings.eval_preflight_base_delay_seconds))
    max_delay = min(3.0, max(base, float(eval_settings.eval_preflight_max_delay_seconds)))

    headers: dict[str, str] = {}
    if bearer_token:
        headers["Authorization"] = f"Bearer {bearer_token}"

    last_error = ""
    for attempt in range(attempts):
        try:
            response = await client.get(f"{eval_settings.target_api_url}/health", headers=headers)
            if response.status_code < 500:
                logger.info("Preflight backend check OK: status=%s", response.status_code)
                return
            last_error = f"status={response.status_code}"
        except Exception as error:
            last_error = str(error)

        is_last = attempt >= attempts - 1
        if is_last:
            break
        delay = min(max_delay, base * (2 ** attempt))
        logger.warning(
            "Preflight check belum siap (attempt=%d/%d, detail=%s). Retry dalam %.2fs",
            attempt + 1,
            attempts,
            last_error,
            delay,
        )
        await asyncio.sleep(delay)

    raise RuntimeError(f"Backend preflight check gagal: {last_error or 'unknown_error'}")


async def fetch_api_result(
    client: httpx.AsyncClient,
    case: Dict[str, Any],
    bearer_token: str | None,
) -> Dict[str, Any]:
    """
    Menembak API `/api/ask/stream` secara asinkronus, mengurai chunk stream, dan menstrukturkan hasilnya ke format RAGAS dataset.
    Tujuan: Mengambil data jawaban riil (live generation) beserta teks referensi konteks ayat/tafsir dari core system.
    """
    payload = {
        "pertanyaan": case["pertanyaan"],
        "top_k": int(case.get("top_k", 3) or 3),
    }
    if case.get("riwayat_percakapan"):
        payload["riwayat_percakapan"] = case["riwayat_percakapan"]
    if case.get("session_total_chars") is not None:
        payload["session_total_chars"] = int(case["session_total_chars"])
    if case.get("session_total_tokens") is not None:
        payload["session_total_tokens"] = int(case["session_total_tokens"])
    elif case.get("session_total_chars") is not None:
        payload["session_total_tokens"] = _estimate_tokens_from_chars(int(case["session_total_chars"]))

    start_time = time.time()
    headers = {eval_settings.ragas_profile_header: eval_settings.ragas_profile_value}
    if bearer_token:
        headers["Authorization"] = f"Bearer {bearer_token}"

    attempts = min(max(1, int(eval_settings.eval_fetch_retry_attempts)), INTEGRATION_FETCH_RETRY_ATTEMPTS)
    last_error = ""
    
    for attempt in range(attempts):
        try:
            response = await client.post(
                f"{eval_settings.target_api_url}/api/ask/stream",
                json=payload,
                headers=headers,
            )
            # Konversi status khusus (seperti 429 Rate Limit) menjadi bentuk eksepsi agar memicu logika eksponensial backoff
            if is_retryable_status(response.status_code):
                raise httpx.HTTPStatusError(
                    message=f"Retryable status {response.status_code}",
                    request=response.request,
                    response=response,
                )
            response.raise_for_status()

            # Parsing respons Server-Sent Events (SSE) menjadi dictionary payload data aplikasi
            data = parse_sse_payload(response.text)
            answer_text = (data.get("jawaban_llm", "") or "").strip()
            has_refs = bool(data.get("referensi"))
            if not answer_text and not has_refs:
                raise RuntimeError("empty_sse_payload")

            # Deteksi apakah sistem backend melakukan fallback otomatis akibat eror API eksternal LLM
            if BACKEND_FALLBACK_MARKER in answer_text.lower():
                return {
                    "id": case.get("id"),
                    "pertanyaan": case["pertanyaan"],
                    "jawaban_llm": answer_text,
                    "contexts": [],
                    "ground_truth": case.get("jawaban_referensi", ""),
                    "latency": time.time() - start_time,
                    "status": "error",
                    "error_msg": "backend_llm_fallback",
                }

            # Rekonstruksi struktur gabungan teks referensi sebagai bahan ukur kedekatan konteks (Context Precision)
            contexts = build_contexts_from_references(
                data.get("referensi", []),
                terjemahan_chars=int(eval_settings.eval_context_terjemahan_chars),
                tafsir_wajiz_chars=int(eval_settings.eval_context_tafsir_wajiz_chars),
                tafsir_tahlili_chars=int(eval_settings.eval_context_tafsir_tahlili_chars),
                wajiz_label="Tafsir Wajiz",
                tahlili_label="Tafsir Tahlili",
            )
            return {
                "id": case.get("id"),
                "kategori": case.get("kategori", ""),
                "topik": case.get("topik", ""),
                "intent_target": case.get("intent_target", ""),
                "requires_history": bool(case.get("requires_history")),
                "pertanyaan": case["pertanyaan"],
                "jawaban_llm": answer_text,
                "contexts": contexts,
                "ground_truth": case.get("jawaban_referensi", ""),
                "latency": time.time() - start_time,
                "status": "success",
            }
        except Exception as error:
            last_error = str(error)
            retryable = is_retryable_fetch_error(error)
            is_last = attempt >= attempts - 1
            if not retryable or is_last:
                logger.error("Error fetching case %s: %s", case.get("id", "N/A"), error)
                break

            # Ekstraksi header 'Retry-After' jika tersedia untuk menghormati batasan rate-limiting server target
            retry_after_seconds = None
            if isinstance(error, httpx.HTTPStatusError):
                retry_after_seconds = parse_retry_after_seconds(error.response.headers.get("Retry-After"))
            
            sleep_for = compute_backoff_delay(
                attempt,
                retry_after_seconds=retry_after_seconds,
                base_delay_seconds=float(eval_settings.eval_fetch_retry_base_delay_seconds),
                max_delay_seconds=float(eval_settings.eval_fetch_retry_max_delay_seconds),
                jitter_seconds=float(eval_settings.eval_fetch_retry_jitter_seconds),
                honor_retry_after=bool(eval_settings.eval_fetch_retry_honor_retry_after),
            )
            sleep_for = min(float(sleep_for), INTEGRATION_FETCH_BACKOFF_MAX_SECONDS)
            logger.warning(
                "Retry case id=%s attempt=%d/%d in %.2fs (%s)",
                case.get("id", "N/A"),
                attempt + 1,
                attempts,
                sleep_for,
                type(error).__name__,
            )
            await asyncio.sleep(sleep_for)

    # Mengembalikan skema dict berstatus eror jika seluruh percobaan pemanggilan HTTP berujung gagal
    return {
        "id": case.get("id"),
        "kategori": case.get("kategori", ""),
        "topik": case.get("topik", ""),
        "intent_target": case.get("intent_target", ""),
        "requires_history": bool(case.get("requires_history")),
        "pertanyaan": case["pertanyaan"],
        "jawaban_llm": "ERROR",
        "contexts": [],
        "ground_truth": case.get("jawaban_referensi", ""),
        "latency": time.time() - start_time,
        "status": "error",
        "error_msg": last_error or "fetch_failed",
    }


# 5. TITIK MASUK UTAMA SISTEM ORKESTRASI (MAIN RUNNER LAYER)

def main() -> None:
    """
    Titik awal eksekusi program (entry point). Membuka dataset, mengelola antrean pekerja asinkronus,
    menjalankan evaluasi RAGAS, dan mencetak ringkasan laporan akhir ke stdout.
    """
    bearer_token = _resolve_bearer_token()
    logger.info("Starting lightweight RAGAS evaluation using API: %s", eval_settings.target_api_url)

    # Memuat file konfigurasi skenario uji repositori lokal
    with open(eval_settings.eval_dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    test_cases = data.get("test_cases", [])

    case_limit = _resolve_ragas_case_limit()
    selected_cases = _select_integration_cases(test_cases, case_limit)
    _validate_integration_case_coverage(selected_cases)

    logger.info("Loaded %d core RAGAS case(s).", len(selected_cases))
    logger.info("Selected case IDs (ordered): %s", [case.get("id") for case in selected_cases])

    # Konfigurasi parameter kontrol konkurensi antrean asinkronus (Async Concurrency Controls)
    concurrency = max(1, int(eval_settings.eval_api_concurrency))
    queue_max = max(concurrency * 2, len(selected_cases))
    timeout_seconds = max(20.0, float(eval_settings.eval_http_timeout_seconds))
    request_interval = max(0.0, float(eval_settings.eval_request_interval_seconds))

    case_queue: asyncio.Queue[Dict[str, Any] | None] = asyncio.Queue(maxsize=queue_max)
    results: list[Dict[str, Any]] = []
    case_order = {case.get("id"): idx for idx, case in enumerate(selected_cases)}

    timeout = httpx.Timeout(timeout=timeout_seconds, connect=min(12.0, timeout_seconds))
    limits = httpx.Limits(
        max_connections=max(4, concurrency * 2),
        max_keepalive_connections=max(2, concurrency),
    )

    async def _run_fetches() -> None:
        """Fungsi pembungkus siklus asinkronus untuk inisialisasi Client dan Worker Tasks."""
        async with httpx.AsyncClient(trust_env=False, timeout=timeout, limits=limits) as client:
            await _wait_for_backend_ready(client, bearer_token)

            async def _worker(worker_idx: int) -> None:
                """Pekerja internal (internal worker thread) pengekstrak data dari antrean."""
                while True:
                    item = await case_queue.get()
                    try:
                        if item is None:  # Sentinel value / penanda antrean telah habis
                            return
                        logger.info(
                            "Worker-%d processing Case ID %s: %s",
                            worker_idx,
                            item.get("id", "N/A"),
                            item.get("topik", ""),
                        )
                        result = await fetch_api_result(client, item, bearer_token)
                        results.append(result)
                        logger.info(
                            "Worker-%d completed Case ID %s with status=%s latency=%.2fs",
                            worker_idx,
                            item.get("id", "N/A"),
                            result.get("status", "unknown"),
                            float(result.get("latency", 0.0) or 0.0),
                        )
                        if request_interval > 0:
                            await asyncio.sleep(request_interval)
                    finally:
                        case_queue.task_done()

            # Instansiasi task pool konkurensi pekerja asinkronus
            workers = [asyncio.create_task(_worker(idx + 1)) for idx in range(concurrency)]
            logger.info(
                "Dispatching %d case(s) with concurrency=%d timeout=%.1fs",
                len(selected_cases),
                concurrency,
                timeout_seconds,
            )
            
            # Memasukkan elemen skenario kasus uji ke dalam antrean (Queue feeding)
            for case in selected_cases:
                await case_queue.put(case)
            # Memasukkan objek None sebagai tanda terminasi bagi masing-masing worker
            for _ in range(concurrency):
                await case_queue.put(None)
                
            await case_queue.join()
            for worker in workers:
                await worker

    # Menjalankan loop utama operasi I/O networking asinkronus
    asyncio.run(_run_fetches())

    # Rekonstruksi urutan hasil agar bersesuaian dengan format index awal dataset uji
    ordered_results = sorted(results, key=lambda item: case_order.get(item.get("id"), len(case_order)))
    success_results = [row for row in ordered_results if row.get("status") == "success"]
    if not success_results:
        raise RuntimeError("Tidak ada hasil sukses untuk dievaluasi oleh RAGAS.")

     
    # 6. PENGEKSEKSIAN & GENERASI LAPORAN RAGAS PIPELINE
    
    logger.info("Running RAGAS on %d successful record(s)...", len(success_results))
    evaluator = RagasEvaluator()
    report_df = evaluator.run_evaluation(success_results)
    report_path = evaluator.save_report(report_df, f"ragas_lite_{int(time.time())}.csv")
    evaluator.validate_metric_guardrail(report_df)

    # Cetak Resume Ringkasan ke Konsol (Console Presentation Layer)
    print("\n" + "=" * 50)
    print("RESUME EVALUASI RAGAS LITE")
    print("=" * 50)
    summary = evaluator.build_core_metric_summary(report_df)
    for metric_name, stats in summary.items():
        avg = stats.get("avg")
        coverage = int(stats.get("coverage", 0) or 0)
        total = int(stats.get("total", len(report_df)) or len(report_df))
        if avg is None:
            print(f"{metric_name:25}: N/A")
            continue
        print(f"{metric_name:25}: {float(avg):.4f} (coverage {coverage}/{total})")

    print("=" * 50)
    print(f"Detail report saved to: {report_path}")


if __name__ == "__main__":
    main()