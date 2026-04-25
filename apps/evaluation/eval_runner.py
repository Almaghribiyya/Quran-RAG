# WHY: File ini adalah runner utama untuk evaluasi Ragas. 
# IA menghubungkan Backend API dengan framework Ragas untuk menghasilkan skor kualitas.
# Ref: apps/evaluation/eval_core/pipeline.py

import asyncio
import logging
import json
import time
import os
import random
import sys
from pathlib import Path
from typing import List, Dict, Any
import urllib.error
import urllib.request
import httpx

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "apps" / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval_core.pipeline import RagasEvaluator
from eval_core.constants import eval_settings

try:
    import firebase_admin
    from firebase_admin import auth, credentials
except Exception:
    firebase_admin = None
    auth = None
    credentials = None

# Setup Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("EvalRunner")

BACKEND_FALLBACK_MARKER = "mesin penalaran ai kami sedang mengalami gangguan"
REQUIRED_CORE_RAGAS_INTENTS = {
    "ask_tema",
    "ask_ayat_spesifik",
    "ask_tafsir_surah",
    "ask_kisah",
    "ask_quran_metadata",
}


def _clip_text(text: str, max_chars: int) -> str:
    value = (text or "").strip()
    if len(value) <= max_chars:
        return value
    return value[:max_chars].rstrip() + "..."


def _get_firebase_api_key() -> str:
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


def _validate_core_ragas_coverage(cases: List[Dict[str, Any]]) -> None:
    covered_intents = {
        str(case.get("intent_target", "")).strip()
        for case in cases
        if str(case.get("intent_target", "")).strip()
    }
    missing_intents = sorted(REQUIRED_CORE_RAGAS_INTENTS - covered_intents)
    if missing_intents:
        raise RuntimeError(
            "Dataset RAGAS belum mencakup semua skenario inti. "
            f"Intent yang belum ada: {', '.join(missing_intents)}"
        )

    followup_cases = [case for case in cases if bool(case.get("requires_history"))]
    if len(followup_cases) < 2:
        raise RuntimeError(
            "Dataset RAGAS wajib memiliki minimal 2 skenario follow-up ambigu "
            "dengan requires_history=true."
        )


def parse_sse_payload(raw_text: str) -> Dict[str, Any]:
    """Parse SSE text payload endpoint /api/ask/stream menjadi bentuk respons final."""
    answer_buffer = ""
    references: List[Dict[str, Any]] = []
    top_score = 0.0

    for line in raw_text.splitlines():
        if not line.startswith("data:"):
            continue

        event_raw = line[5:].strip()
        if not event_raw:
            continue

        try:
            event = json.loads(event_raw)
        except json.JSONDecodeError:
            continue

        event_type = str(event.get("type", ""))

        if event_type == "referensi":
            references = event.get("referensi", []) or []
            top_score = float(event.get("skor_tertinggi", 0.0) or 0.0)
        elif event_type == "token":
            answer_buffer += str(event.get("content", ""))
        elif event_type == "complete":
            response = event.get("response", {}) or {}
            return {
                "jawaban_llm": response.get("jawaban_llm", answer_buffer),
                "referensi": response.get("referensi", references),
                "skor_tertinggi": response.get("skor_tertinggi", top_score),
            }

    return {
        "jawaban_llm": answer_buffer,
        "referensi": references,
        "skor_tertinggi": top_score,
    }


def _is_retryable_status(status_code: int) -> bool:
    return status_code in {408, 409, 425, 429, 500, 502, 503, 504}


def _compute_backoff_delay(attempt_index: int) -> float:
    base = max(0.1, float(eval_settings.eval_fetch_retry_base_delay_seconds))
    max_delay = max(base, float(eval_settings.eval_fetch_retry_max_delay_seconds))
    jitter = max(0.0, float(eval_settings.eval_fetch_retry_jitter_seconds))
    delay = min(max_delay, base * (2 ** max(0, attempt_index)))
    return delay + (random.uniform(0.0, jitter) if jitter > 0 else 0.0)

async def fetch_api_result(
    client: httpx.AsyncClient,
    case: Dict[str, Any],
    bearer_token: str | None,
) -> Dict[str, Any]:
    """Panggil API Backend untuk mendapatkan jawaban dan konteks."""
    payload = {
        "pertanyaan": case["pertanyaan"],
        "top_k": int(case.get("top_k", 3) or 3),
    }
    if case.get("riwayat_percakapan"):
        payload["riwayat_percakapan"] = case["riwayat_percakapan"]
    if case.get("session_total_chars") is not None:
        payload["session_total_chars"] = int(case["session_total_chars"])
    
    start_time = time.time()
    headers = {
        eval_settings.ragas_profile_header: eval_settings.ragas_profile_value,
    }
    if bearer_token:
        headers["Authorization"] = f"Bearer {bearer_token}"

    attempts = max(1, int(eval_settings.eval_fetch_retry_attempts))
    last_error = ""
    for attempt in range(attempts):
        try:
            response = await client.post(
                f"{eval_settings.target_api_url}/api/ask/stream",
                json=payload,
                headers=headers,
                timeout=60.0,
            )
            if _is_retryable_status(response.status_code):
                raise httpx.HTTPStatusError(
                    message=f"Retryable status {response.status_code}",
                    request=response.request,
                    response=response,
                )
            response.raise_for_status()
            data = parse_sse_payload(response.text)
            answer_text = (data.get("jawaban_llm", "") or "").strip()

            if BACKEND_FALLBACK_MARKER in answer_text.lower():
                return {
                    "pertanyaan": case["pertanyaan"],
                    "jawaban_llm": answer_text,
                    "contexts": [],
                    "ground_truth": case.get("jawaban_referensi", ""),
                    "latency": time.time() - start_time,
                    "status": "error",
                    "error_msg": "backend_llm_fallback",
                }

            contexts = [
                (
                    f"Surah {ref['surah']} Ayat {ref['ayat']}: "
                    f"{_clip_text(ref.get('terjemahan', ''), int(eval_settings.eval_context_terjemahan_chars))} "
                    f"(Tafsir Wajiz: {_clip_text(ref.get('tafsir_wajiz', ''), int(eval_settings.eval_context_tafsir_wajiz_chars))}; "
                    f"Tafsir Tahlili: {_clip_text(ref.get('tafsir_tahlili', ''), int(eval_settings.eval_context_tafsir_tahlili_chars))})"
                )
                for ref in data.get("referensi", [])
            ]

            return {
                "id": case.get("id"),
                "kategori": case.get("kategori", ""),
                "topik": case.get("topik", ""),
                "pertanyaan": case["pertanyaan"],
                "jawaban_llm": answer_text,
                "contexts": contexts,
                "ground_truth": case.get("jawaban_referensi", ""),
                "latency": time.time() - start_time,
                "status": "success",
            }
        except Exception as error:
            last_error = str(error)
            retryable = isinstance(error, (
                httpx.TimeoutException,
                httpx.TransportError,
                httpx.HTTPStatusError,
            ))
            if isinstance(error, httpx.HTTPStatusError):
                retryable = _is_retryable_status(error.response.status_code)
            is_last = attempt >= attempts - 1
            if not retryable or is_last:
                logger.error(
                    "Error fetching case %s: %s",
                    case.get("id", "N/A"),
                    error,
                )
                break
            await asyncio.sleep(_compute_backoff_delay(attempt))

    return {
        "id": case.get("id"),
        "kategori": case.get("kategori", ""),
        "topik": case.get("topik", ""),
        "pertanyaan": case["pertanyaan"],
        "jawaban_llm": "ERROR",
        "contexts": [],
        "ground_truth": case.get("jawaban_referensi", ""),
        "latency": time.time() - start_time,
        "status": "error",
        "error_msg": last_error or "fetch_failed",
    }

async def main():
    bearer_token = _resolve_bearer_token()

    logger.info(f"Starting Evaluation using API: {eval_settings.target_api_url}")
    
    # 1. Load Dataset
    dataset_path = eval_settings.eval_dataset_path
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        test_cases = data.get("test_cases", [])
        
    # Filter hanya kasus positif + mode ragas agar metrik tetap valid.
    positive_cases = [
        c
        for c in test_cases
        if c.get("should_answer", True) and str(c.get("eval_mode", "ragas")).lower() == "ragas"
    ]
    if eval_settings.max_positive_cases > 0:
        positive_cases = positive_cases[: eval_settings.max_positive_cases]
    _validate_core_ragas_coverage(positive_cases)
    logger.info(f"Loaded {len(positive_cases)} positive test cases.")

    # 2. Get API Results (queue + concurrency limit untuk profil evaluasi).
    queue_max = max(1, int(eval_settings.eval_api_queue_max_size))
    concurrency = max(1, int(eval_settings.eval_api_concurrency))
    case_queue: asyncio.Queue[Dict[str, Any] | None] = asyncio.Queue(maxsize=queue_max)
    results: list[Dict[str, Any]] = []

    for case in positive_cases:
        await case_queue.put(case)
    for _ in range(concurrency):
        await case_queue.put(None)

    async with httpx.AsyncClient(trust_env=False) as client:
        async def _worker(worker_idx: int):
            while True:
                item = await case_queue.get()
                try:
                    if item is None:
                        return
                    logger.info(
                        "Worker-%d processing Case ID %s: %s",
                        worker_idx,
                        item.get("id", "N/A"),
                        item.get("topik", ""),
                    )
                    res = await fetch_api_result(client, item, bearer_token)
                    results.append(res)
                    await asyncio.sleep(0.3)
                finally:
                    case_queue.task_done()

        workers = [asyncio.create_task(_worker(idx + 1)) for idx in range(concurrency)]
        await case_queue.join()
        for worker in workers:
            await worker

    # 3. Run Ragas Evaluation
    evaluator = RagasEvaluator()
    # Filter sukses saja
    success_results = [r for r in results if r["status"] == "success"]
    
    if not success_results:
        logger.error("No successful API results to evaluate.")
        return

    logger.info(f"Running Ragas on {len(success_results)} records...")
    report_df = evaluator.run_evaluation(success_results)
    
    # 4. Save hasil dulu (meski guardrail gagal) agar artefak evaluasi tetap tersedia.
    report_path = evaluator.save_report(report_df, f"ragas_full_{int(time.time())}.csv")
    evaluator.validate_metric_guardrail(report_df)
    
    # Print summary sederhana
    print("\n" + "="*50)
    print("RESUME EVALUASI RAGAS")
    print("="*50)
    summary = evaluator.build_core_metric_summary(report_df)
    for metric_name, stats in summary.items():
        avg = stats.get("avg")
        coverage = int(stats.get("coverage", 0) or 0)
        total = int(stats.get("total", len(report_df)) or len(report_df))
        if avg is None:
            print(f"{metric_name:25}: N/A")
            continue
        print(f"{metric_name:25}: {float(avg):.4f} (coverage {coverage}/{total})")

    print("-"*50)
    print("OPTIMIZATION BUCKETS (RAGAS-ONLY)")
    buckets = evaluator.build_ragas_optimization_buckets(report_df)
    for metric_name, data in buckets.items():
        threshold = float(data.get("threshold", 0.0) or 0.0)
        failed_count = int(data.get("failed_count", 0) or 0)
        failed_rows = data.get("failed_rows", [])
        recommendation = str(data.get("recommendation", "")).strip()
        print(
            f"{metric_name:25}: failed={failed_count} "
            f"(threshold {threshold:.2f}, rows={failed_rows})"
        )
        print(f"  -> {recommendation}")
    print("="*50)
    print(f"Detail report saved to: {report_path}")

if __name__ == "__main__":
    asyncio.run(main())
