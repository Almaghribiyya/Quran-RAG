# WHY: File ini adalah runner utama untuk evaluasi Ragas. 
# IA menghubungkan Backend API dengan framework Ragas untuk menghasilkan skor kualitas.
# Ref: apps/evaluation/eval_core/pipeline.py

import asyncio
import logging
import json
import time
import os
import sys
from pathlib import Path
from typing import List, Dict, Any
import urllib.error
import urllib.request
import httpx
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "apps" / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval_core.pipeline import RagasEvaluator
from eval_core.constants import eval_settings
from eval_core.metrics import ACTIVE_RAGAS_METRICS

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
    try:
        headers = {}
        if bearer_token:
            headers["Authorization"] = f"Bearer {bearer_token}"

        response = await client.post(
            f"{eval_settings.target_api_url}/api/ask/stream",
            json=payload,
            headers=headers,
            timeout=60.0
        )
        response.raise_for_status()
        data = parse_sse_payload(response.text)
        answer_text = (data.get("jawaban_llm", "") or "").strip()

        # Jika backend mengembalikan fallback (LLM gagal), jangan dipakai untuk
        # scoring Ragas agar metrik tidak bias dan token evaluator tidak terbuang.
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
        
        # Ekstrak konteks dari referensi untuk Ragas
        # Ragas butuh List[str] untuk contexts
        contexts = [
            (
                f"Surah {ref['surah']} Ayat {ref['ayat']}: "
                f"{_clip_text(ref.get('terjemahan', ''), 220)} "
                f"(Tafsir: {_clip_text(ref.get('tafsir_wajiz', ''), 180)})"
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
            "status": "success"
        }
    except Exception as e:
        logger.error("Error fetching case %s: %s", case.get("id", "N/A"), e)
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
            "error_msg": str(e)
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

    # 2. Get API Results
    results = []
    async with httpx.AsyncClient() as client:
        # Menjalankan secara sekuensial untuk menghindari rate limit API/LLM berlebihan
        for case in positive_cases:
            logger.info(f"Processing Case ID {case.get('id', 'N/A')}: {case['topik']}")
            res = await fetch_api_result(client, case, bearer_token)
            results.append(res)
            # Jeda kecil
            await asyncio.sleep(1)

    # 3. Run Ragas Evaluation
    evaluator = RagasEvaluator()
    # Filter sukses saja
    success_results = [r for r in results if r["status"] == "success"]
    
    if not success_results:
        logger.error("No successful API results to evaluate.")
        return

    logger.info(f"Running Ragas on {len(success_results)} records...")
    report_df = evaluator.run_evaluation(success_results)
    
    # 4. Save & Show Results
    report_path = evaluator.save_report(report_df, f"ragas_full_{int(time.time())}.csv")
    
    # Print summary sederhana
    print("\n" + "="*50)
    print("RESUME EVALUASI RAGAS")
    print("="*50)
    # Cetak hanya metrik aktif agar tidak ikut kolom lain yang bukan metrik.
    metric_cols = [col for col in ACTIVE_RAGAS_METRICS if col in report_df.columns]
    for col in metric_cols:
        series = pd.to_numeric(report_df[col], errors="coerce")
        if series.notna().sum() == 0:
            print(f"{col:25}: N/A")
            continue
        avg_score = float(series.mean())
        coverage = int(series.notna().sum())
        print(f"{col:25}: {avg_score:.4f} (coverage {coverage}/{len(report_df)})")
    print("="*50)
    print(f"Detail report saved to: {report_path}")

if __name__ == "__main__":
    asyncio.run(main())
