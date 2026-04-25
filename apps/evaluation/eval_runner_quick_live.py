"""Quick RAGAS runner untuk trial cepat di endpoint live lokal.

Tujuan:
- Menjalankan evaluasi inti dengan 3 metrik aktif (faithfulness, answer_relevancy,
  context_precision) dalam durasi jauh lebih singkat daripada full run.
- Tetap memanggil endpoint live `/api/ask/stream`, bukan mock.

Penggunaan (PowerShell):
  $env:EVAL_BEARER_TOKEN='<id_token>'
  .venv\Scripts\python.exe apps/evaluation/eval_runner_quick_live.py
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import httpx

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "apps" / "backend"
EVAL_DIR = ROOT_DIR / "apps" / "evaluation"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval_core.constants import eval_settings
from eval_core.pipeline import RagasEvaluator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("EvalQuickLive")

BACKEND_FALLBACK_MARKER = "mesin penalaran ai kami sedang mengalami gangguan"
CORE_INTENTS = (
    "ask_tema",
    "ask_ayat_spesifik",
    "ask_tafsir_surah",
    "ask_quran_metadata",
    "ask_kisah",
)


def _clip_text(text: str, max_chars: int) -> str:
    value = (text or "").strip()
    return value if len(value) <= max_chars else value[:max_chars].rstrip() + "..."


def parse_sse_payload(raw_text: str) -> dict[str, Any]:
    answer_buffer = ""
    references: list[dict[str, Any]] = []
    top_score = 0.0
    for line in raw_text.splitlines():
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
        if etype == "referensi":
            references = event.get("referensi", []) or []
            top_score = float(event.get("skor_tertinggi", 0.0) or 0.0)
        elif etype == "token":
            answer_buffer += str(event.get("content", ""))
        elif etype == "complete":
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


def select_quick_cases(all_cases: list[dict[str, Any]], max_cases: int) -> list[dict[str, Any]]:
    positive = [
        case for case in all_cases
        if case.get("should_answer", True)
        and str(case.get("eval_mode", "ragas")).lower() == "ragas"
    ]

    selected: list[dict[str, Any]] = []
    used_ids: set[Any] = set()

    manual_ids = [item.strip() for item in os.getenv("EVAL_QUICK_CASE_IDS", "").split(",") if item.strip()]
    if manual_ids:
        id_set = set(manual_ids)
        manual_selected = [case for case in positive if str(case.get("id")) in id_set]
        return manual_selected[:max_cases]

    # Pilih satu sampel representatif per intent inti.
    for intent in CORE_INTENTS:
        found = next((c for c in positive if c.get("intent_target") == intent), None)
        if not found:
            continue
        case_id = found.get("id")
        if case_id in used_ids:
            continue
        selected.append(found)
        used_ids.add(case_id)

    # Tambah satu kasus follow-up ambigu jika tersedia.
    followup_case = next((c for c in positive if bool(c.get("requires_history"))), None)
    if followup_case and followup_case.get("id") not in used_ids:
        selected.append(followup_case)
        used_ids.add(followup_case.get("id"))

    # Fallback bila jumlah intent di dataset lebih sedikit.
    for case in positive:
        if len(selected) >= max_cases:
            break
        case_id = case.get("id")
        if case_id in used_ids:
            continue
        selected.append(case)
        used_ids.add(case_id)

    return selected[:max_cases]


async def fetch_case(
    client: httpx.AsyncClient,
    case: dict[str, Any],
    bearer_token: str | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "pertanyaan": case["pertanyaan"],
        "top_k": int(case.get("top_k", 3) or 3),
    }
    if case.get("riwayat_percakapan"):
        payload["riwayat_percakapan"] = case["riwayat_percakapan"]
    if case.get("session_total_chars") is not None:
        payload["session_total_chars"] = int(case["session_total_chars"])

    headers: dict[str, str] = {
        eval_settings.ragas_profile_header: eval_settings.ragas_profile_value,
    }
    if bearer_token:
        headers["Authorization"] = f"Bearer {bearer_token}"

    started = time.time()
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
            parsed = parse_sse_payload(response.text)
            answer_text = (parsed.get("jawaban_llm", "") or "").strip()
            if BACKEND_FALLBACK_MARKER in answer_text.lower():
                return {
                    "id": case.get("id"),
                    "pertanyaan": case["pertanyaan"],
                    "jawaban_llm": answer_text,
                    "contexts": [],
                    "ground_truth": case.get("jawaban_referensi", ""),
                    "status": "error",
                    "latency": time.time() - started,
                    "error_msg": "backend_llm_fallback",
                }

            contexts = [
                (
                    f"Surah {ref['surah']} Ayat {ref['ayat']}: "
                    f"{_clip_text(ref.get('terjemahan', ''), int(eval_settings.eval_context_terjemahan_chars))} "
                    f"(Wajiz: {_clip_text(ref.get('tafsir_wajiz', ''), int(eval_settings.eval_context_tafsir_wajiz_chars))}; "
                    f"Tahlili: {_clip_text(ref.get('tafsir_tahlili', ''), int(eval_settings.eval_context_tafsir_tahlili_chars))})"
                )
                for ref in parsed.get("referensi", [])
            ]
            return {
                "id": case.get("id"),
                "pertanyaan": case["pertanyaan"],
                "jawaban_llm": answer_text,
                "contexts": contexts,
                "ground_truth": case.get("jawaban_referensi", ""),
                "status": "success",
                "latency": time.time() - started,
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
            if not retryable or attempt >= attempts - 1:
                break
            await asyncio.sleep(_compute_backoff_delay(attempt))

    return {
        "id": case.get("id"),
        "pertanyaan": case["pertanyaan"],
        "jawaban_llm": "ERROR",
        "contexts": [],
        "ground_truth": case.get("jawaban_referensi", ""),
        "status": "error",
        "latency": time.time() - started,
        "error_msg": last_error or "fetch_failed",
    }


async def main() -> None:
    token = (os.getenv("EVAL_BEARER_TOKEN") or "").strip()
    if not token:
        logger.warning(
            "EVAL_BEARER_TOKEN belum di-set. Jika auth backend aktif, request evaluasi kemungkinan gagal 401."
        )

    dataset_path = Path(eval_settings.eval_dataset_path)
    if not dataset_path.is_absolute():
        dataset_path = ROOT_DIR / dataset_path
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    all_cases = data.get("test_cases", [])

    max_cases = int(os.getenv("EVAL_QUICK_MAX_CASES", "3"))
    quick_cases = select_quick_cases(all_cases, max_cases=max_cases)
    logger.info("Quick cases selected: %d", len(quick_cases))
    logger.info(
        "Case IDs: %s",
        [case.get("id") for case in quick_cases],
    )

    # trust_env=False agar tidak terpengaruh HTTP(S)_PROXY saat call localhost.
    results: list[dict[str, Any]] = []
    async with httpx.AsyncClient(trust_env=False) as client:
        for case in quick_cases:
            logger.info("Running case id=%s topik=%s", case.get("id"), case.get("topik", ""))
            outcome = await fetch_case(client, case, token or None)
            results.append(outcome)
            await asyncio.sleep(0.25)

    success = [item for item in results if item["status"] == "success"]
    if not success:
        raise RuntimeError("Tidak ada hasil sukses dari endpoint live untuk dievaluasi.")

    evaluator = RagasEvaluator()
    df = evaluator.run_evaluation(success)
    report_name = f"ragas_quick_live_{int(time.time())}.csv"
    report_path = evaluator.save_report(df, report_name)
    enforce_guardrail = str(os.getenv("EVAL_QUICK_ENFORCE_GUARDRAIL", "false")).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    guardrail_error = ""
    if enforce_guardrail:
        evaluator.validate_metric_guardrail(df)
    else:
        try:
            evaluator.validate_metric_guardrail(df)
        except Exception as error:
            guardrail_error = str(error)

    summary = evaluator.build_core_metric_summary(df)
    buckets = evaluator.build_ragas_optimization_buckets(df)

    print("\n" + "=" * 56)
    print("RAGAS QUICK LIVE SUMMARY")
    print("=" * 56)
    print(f"API target     : {eval_settings.target_api_url}")
    print(f"Cases evaluated: {len(success)}/{len(quick_cases)}")
    for metric_name, stats in summary.items():
        avg = stats.get("avg")
        coverage = int(stats.get("coverage", 0) or 0)
        total = int(stats.get("total", len(df)) or len(df))
        if avg is None:
            print(f"{metric_name:20}: N/A")
        else:
            print(f"{metric_name:20}: {float(avg):.4f} (coverage {coverage}/{total})")
    print("-" * 56)
    print("Optimization buckets:")
    for metric_name, bucket in buckets.items():
        print(
            f"- {metric_name}: failed={bucket['failed_count']} "
            f"(threshold {float(bucket['threshold']):.2f}, rows={bucket['failed_rows']})"
        )
    if guardrail_error:
        print("-" * 56)
        print(f"Guardrail status: NOT PASSED (non-blocking quick mode)\n{guardrail_error}")
    print("=" * 56)
    print(f"Report: {report_path}")


if __name__ == "__main__":
    asyncio.run(main())
