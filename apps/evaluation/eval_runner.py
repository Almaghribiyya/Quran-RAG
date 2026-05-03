"""
Why: File ini adalah runner utama untuk evaluasi pipeline RAG menggunakan framework Ragas.
Kegunaan & Manfaat: Menghubungkan dataset pengujian lokal dengan Backend API yang hidup (live) untuk menghasilkan metrik obyektif (Faithfulness, Answer Relevancy, Context Precision) tanpa perlu campur tangan manusia (automated evaluation).

Referensi & Dependensi:
- Ragas Framework: https://docs.ragas.io/
- FastAPI/httpx Async Client: https://www.python-httpx.org/async/
"""
import asyncio
import logging
import json
import time
import os
import sys
import math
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
from eval_core.live_eval_utils import (
    build_contexts_from_references,
    compute_backoff_delay,
    is_retryable_fetch_error,
    is_retryable_status,
    parse_retry_after_seconds,
    parse_sse_payload,
)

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
CORE_INTENT_PRIORITY = (
    "ask_tema",
    "ask_ayat_spesifik",
    "ask_tafsir_surah",
    "ask_quran_metadata",
    "ask_kisah",
)
HIGH_VALUE_TOPICS = (
    "riba",
    "shalat",
    "orang tua",
    "musa",
    "al-ikhlas",
)
RAGAS_CASE_LIMIT = 10
PREFERRED_RAGAS_CASE_IDS = (
    1,
    2,
    4,
    7,
    8,
    9,
    10,
    16,
    20,
    21,
)


def _estimate_tokens_from_chars(total_chars: int) -> int:
    return max(0, math.ceil(max(0, total_chars) / 4))


def _compute_case_priority(case: Dict[str, Any]) -> tuple[int, int, int, int]:
    intent = str(case.get("intent_target", "")).strip().lower()
    topic = str(case.get("topik", "")).strip().lower()
    requires_history = bool(case.get("requires_history"))
    top_k = int(case.get("top_k", 3) or 3)
    question_len = len(str(case.get("pertanyaan", "")).strip())

    try:
        intent_rank = CORE_INTENT_PRIORITY.index(intent)
    except ValueError:
        intent_rank = len(CORE_INTENT_PRIORITY) + 5

    high_value_rank = 0 if any(token in topic for token in HIGH_VALUE_TOPICS) else 1
    followup_rank = 0 if requires_history else 1
    cost_rank = max(1, top_k) * max(1, question_len)
    return (intent_rank, high_value_rank, followup_rank, cost_rank)


def _select_ragas_cases(
    test_cases: List[Dict[str, Any]],
    max_positive_cases: int,
) -> List[Dict[str, Any]]:
    positive_cases = [
        c
        for c in test_cases
        if c.get("should_answer", True)
        and str(c.get("eval_mode", "ragas")).lower() == "ragas"
    ]

    if max_positive_cases <= 0:
        max_positive_cases = RAGAS_CASE_LIMIT
    max_positive_cases = min(max_positive_cases, RAGAS_CASE_LIMIT)

    if max_positive_cases >= len(positive_cases):
        return positive_cases

    selected: list[Dict[str, Any]] = []
    used_ids: set[Any] = set()

    preferred_cases = [
        case
        for case_id in PREFERRED_RAGAS_CASE_IDS
        for case in positive_cases
        if case.get("id") == case_id and case.get("id") not in used_ids
    ]
    for case in preferred_cases:
        selected.append(case)
        used_ids.add(case.get("id"))
        if len(selected) >= max_positive_cases:
            return selected[:max_positive_cases]

    for intent in CORE_INTENT_PRIORITY:
        match = next(
            (
                case for case in positive_cases
                if str(case.get("intent_target", "")).strip().lower() == intent
                and case.get("id") not in used_ids
            ),
            None,
        )
        if match is None:
            continue
        selected.append(match)
        used_ids.add(match.get("id"))
        if len(selected) >= max_positive_cases:
            return selected[:max_positive_cases]

    followup_cases = sorted(
        [
            case for case in positive_cases
            if bool(case.get("requires_history")) and case.get("id") not in used_ids
        ],
        key=_compute_case_priority,
    )
    for case in followup_cases[:2]:
        selected.append(case)
        used_ids.add(case.get("id"))
        if len(selected) >= max_positive_cases:
            return selected[:max_positive_cases]

    remaining = sorted(
        [case for case in positive_cases if case.get("id") not in used_ids],
        key=_compute_case_priority,
    )
    for case in remaining:
        selected.append(case)
        used_ids.add(case.get("id"))
        if len(selected) >= max_positive_cases:
            break

    return selected[:max_positive_cases]


def _resolve_effective_max_positive_cases(raw_value: int) -> int:
    if raw_value != RAGAS_CASE_LIMIT:
        logger.info(
            "Runner evaluasi dikunci ke %d kasus agar hemat token dan waktu; "
            "nilai EVAL_MAX_POSITIVE_CASES=%d akan diabaikan.",
            RAGAS_CASE_LIMIT,
            raw_value,
        )
    return RAGAS_CASE_LIMIT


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


async def _wait_for_backend_ready(client: httpx.AsyncClient, bearer_token: str | None) -> None:
    attempts = max(1, int(eval_settings.eval_preflight_attempts))
    base = max(0.2, float(eval_settings.eval_preflight_base_delay_seconds))
    max_delay = max(base, float(eval_settings.eval_preflight_max_delay_seconds))
    headers: dict[str, str] = {}
    if bearer_token:
        headers["Authorization"] = f"Bearer {bearer_token}"

    last_error = ""
    for attempt in range(attempts):
        try:
            response = await client.get(
                f"{eval_settings.target_api_url}/health",
                headers=headers,
            )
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
    """Panggil API Backend untuk mendapatkan jawaban dan konteks."""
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
        payload["session_total_tokens"] = _estimate_tokens_from_chars(
            int(case["session_total_chars"])
        )
    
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
            )
            if is_retryable_status(response.status_code):
                raise httpx.HTTPStatusError(
                    message=f"Retryable status {response.status_code}",
                    request=response.request,
                    response=response,
                )
            response.raise_for_status()
            data = parse_sse_payload(response.text)
            answer_text = (data.get("jawaban_llm", "") or "").strip()
            has_refs = bool(data.get("referensi"))
            if not answer_text and not has_refs:
                raise RuntimeError("empty_sse_payload")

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
                logger.error(
                    "Error fetching case %s: %s",
                    case.get("id", "N/A"),
                    error,
                )
                break
            retry_after_seconds = None
            if isinstance(error, httpx.HTTPStatusError):
                retry_after_seconds = parse_retry_after_seconds(
                    error.response.headers.get("Retry-After")
                )
            sleep_for = compute_backoff_delay(
                attempt,
                retry_after_seconds=retry_after_seconds,
                base_delay_seconds=float(eval_settings.eval_fetch_retry_base_delay_seconds),
                max_delay_seconds=float(eval_settings.eval_fetch_retry_max_delay_seconds),
                jitter_seconds=float(eval_settings.eval_fetch_retry_jitter_seconds),
                honor_retry_after=bool(eval_settings.eval_fetch_retry_honor_retry_after),
            )
            logger.warning(
                "Retry case id=%s attempt=%d/%d in %.2fs (%s)",
                case.get("id", "N/A"),
                attempt + 1,
                attempts,
                sleep_for,
                type(error).__name__,
            )
            await asyncio.sleep(sleep_for)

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
    logger.info("Warming up evaluator metrics (LLM, embeddings, and faithfulness backend)...")
    evaluator = RagasEvaluator()
    logger.info("Evaluator warm-up completed.")

    logger.info(f"Starting Evaluation using API: {eval_settings.target_api_url}")
    
    # 1. Load Dataset
    dataset_path = eval_settings.eval_dataset_path
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        test_cases = data.get("test_cases", [])
        
    # Filter kasus RAGAS dengan strategi core-first agar mode hemat token
    # tetap mempertahankan cakupan intent inti sebelum menambah prioritas lain.
    effective_max_positive_cases = _resolve_effective_max_positive_cases(
        int(eval_settings.max_positive_cases)
    )
    positive_cases = _select_ragas_cases(test_cases, effective_max_positive_cases)
    expected_cases = int(eval_settings.eval_expected_ragas_cases)
    if effective_max_positive_cases <= 0 and expected_cases > 0 and len(positive_cases) != expected_cases:
        raise RuntimeError(
            "Jumlah kasus RAGAS tidak sesuai target full-run. "
            f"Expected={expected_cases}, Actual={len(positive_cases)}"
        )
    _validate_core_ragas_coverage(positive_cases)
    logger.info("Loaded %d positive RAGAS cases.", len(positive_cases))
    logger.info(
        "Selected case IDs (ordered): %s",
        [case.get("id") for case in positive_cases],
    )

    # 2. Get API Results (queue + concurrency limit untuk profil evaluasi).
    queue_max = max(1, int(eval_settings.eval_api_queue_max_size))
    concurrency = max(1, int(eval_settings.eval_api_concurrency))
    case_queue: asyncio.Queue[Dict[str, Any] | None] = asyncio.Queue(maxsize=queue_max)
    results: list[Dict[str, Any]] = []
    case_order = {
        case.get("id"): idx for idx, case in enumerate(positive_cases)
    }

    timeout_seconds = max(30.0, float(eval_settings.eval_http_timeout_seconds))
    timeout = httpx.Timeout(timeout=timeout_seconds, connect=min(20.0, timeout_seconds))
    keepalive = max(2, concurrency * 2)
    limits = httpx.Limits(max_connections=max(8, concurrency * 4), max_keepalive_connections=keepalive)
    async with httpx.AsyncClient(
        trust_env=False,
        timeout=timeout,
        limits=limits,
    ) as client:
        await _wait_for_backend_ready(client, bearer_token)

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
                    logger.info(
                        "Worker-%d completed Case ID %s with status=%s latency=%.2fs",
                        worker_idx,
                        item.get("id", "N/A"),
                        res.get("status", "unknown"),
                        float(res.get("latency", 0.0) or 0.0),
                    )
                    await asyncio.sleep(max(0.0, float(eval_settings.eval_request_interval_seconds)))
                finally:
                    case_queue.task_done()

        workers = [asyncio.create_task(_worker(idx + 1)) for idx in range(concurrency)]
        logger.info(
            "Dispatching %d cases with queue_max=%d and concurrency=%d",
            len(positive_cases),
            queue_max,
            concurrency,
        )
        for case in positive_cases:
            await case_queue.put(case)
        for _ in range(concurrency):
            await case_queue.put(None)
        await case_queue.join()
        for worker in workers:
            await worker

    # 3. Run Ragas Evaluation
    logger.info("Finished live fetch phase: total_results=%d", len(results))
    # Filter sukses saja
    success_results = sorted(
        [r for r in results if r["status"] == "success"],
        key=lambda item: case_order.get(item.get("id"), len(case_order)),
    )
    
    if not success_results:
        logger.error("No successful API results to evaluate.")
        return

    logger.info(f"Running Ragas on {len(success_results)} records...")
    report_df = evaluator.run_evaluation(success_results)
    logger.info("Ragas scoring phase completed.")
    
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
