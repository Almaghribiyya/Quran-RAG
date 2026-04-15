# WHY: File ini adalah runner utama untuk evaluasi Ragas. 
# IA menghubungkan Backend API dengan framework Ragas untuk menghasilkan skor kualitas.
# Ref: apps/evaluation/eval_core/pipeline.py

import asyncio
import logging
import json
import time
from typing import List, Dict, Any
import httpx

from apps.evaluation.eval_core.pipeline import RagasEvaluator
from apps.evaluation.eval_core.constants import eval_settings

# Setup Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("EvalRunner")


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

async def fetch_api_result(client: httpx.AsyncClient, case: Dict[str, Any]) -> Dict[str, Any]:
    """Panggil API Backend untuk mendapatkan jawaban dan konteks."""
    payload = {
        "pertanyaan": case["pertanyaan"],
        "top_k": 3
    }
    
    start_time = time.time()
    try:
        response = await client.post(
            f"{eval_settings.api_url}/api/ask/stream",
            json=payload,
            timeout=60.0
        )
        response.raise_for_status()
        data = parse_sse_payload(response.text)
        
        # Ekstrak konteks dari referensi untuk Ragas
        # Ragas butuh List[str] untuk contexts
        contexts = [
            f"Surah {ref['surah']} Ayat {ref['ayat']}: {ref['terjemahan']} (Tafsir: {ref.get('tafsir_wajiz', '')})"
            for ref in data.get("referensi", [])
        ]
        
        return {
            "pertanyaan": case["pertanyaan"],
            "jawaban_llm": data.get("jawaban_llm", ""),
            "contexts": contexts,
            "ground_truth": case.get("jawaban_referensi", ""),
            "latency": time.time() - start_time,
            "status": "success"
        }
    except Exception as e:
        logger.error(f"Error fetching case {case['id']}: {e}")
        return {
            "pertanyaan": case["pertanyaan"],
            "jawaban_llm": "ERROR",
            "contexts": [],
            "ground_truth": case.get("jawaban_referensi", ""),
            "latency": time.time() - start_time,
            "status": "error",
            "error_msg": str(e)
        }

async def main():
    logger.info(f"Starting Evaluation using API: {eval_settings.api_url}")
    
    # 1. Load Dataset
    dataset_path = "apps/evaluation/eval_dataset.json"
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        test_cases = data.get("test_cases", [])
        
    # Filter hanya kasus yang "should_answer" (positif) untuk Ragas
    positive_cases = [c for c in test_cases if c.get("should_answer", True)]
    logger.info(f"Loaded {len(positive_cases)} positive test cases.")

    # 2. Get API Results
    results = []
    async with httpx.AsyncClient() as client:
        # Menjalankan secara sekuensial untuk menghindari rate limit API/LLM berlebihan
        for case in positive_cases:
            logger.info(f"Processing Case ID {case.get('id', 'N/A')}: {case['topik']}")
            res = await fetch_api_result(client, case)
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
    # Ragas DataFrame biasanya punya kolom metrik di akhir
    metric_cols = [col for col in report_df.columns if col not in ["question", "contexts", "answer", "ground_truth"]]
    for col in metric_cols:
        avg_score = report_df[col].mean()
        print(f"{col:25}: {avg_score:.4f}")
    print("="*50)
    print(f"Detail report saved to: {report_path}")

if __name__ == "__main__":
    asyncio.run(main())
