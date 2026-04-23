# Ragas Pipeline Orkestrator (Evaluation Mode)
#
# WHY:
# - Pipeline ini mengautomasi: Load Dataset → Hitung Metrik → Gen Report.
# - Mengurangi *noise* overhead eksekusi manual bagi asisten AI atau penguji.

import json
import logging
from datasets import Dataset
from ragas import evaluate
from ragas.run_config import RunConfig
import pandas as pd
from typing import List, Dict, Any

from eval_core.metrics import init_metrics
from eval_core.constants import eval_settings

logger = logging.getLogger(__name__)

class RagasEvaluator:
    """Orkestrator untuk menjalankan evaluasi Ragas secara bertahap."""

    def __init__(self):
        self._metrics = init_metrics()
        self._results_dir = eval_settings.eval_output_dir
        
    def _load_json_data(self, file_path: str) -> List[Dict[str, Any]]:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def format_as_ragas_dataset(self, test_results: List[Dict[str, Any]]) -> Dataset:
        """Konversi hasil API kita ke format data Ragas Dataset."""
        # Ragas butuh: question, contexts, answer, ground_truth
        formatted_data = {
            "question": [item["pertanyaan"] for item in test_results],
            "contexts": [item["contexts"] for item in test_results],
            "answer": [item["jawaban_llm"] for item in test_results],
            "ground_truth": [item["ground_truth"] for item in test_results]
        }
        return Dataset.from_dict(formatted_data)

    def run_evaluation(self, test_results: List[Dict[str, Any]]) -> pd.DataFrame:
        """Eksekusi evaluasi metrik Ragas pada data test."""
        logger.info("Starting Ragas evaluation pipeline...")
        
        dataset = self.format_as_ragas_dataset(test_results)
        result = evaluate(
            dataset=dataset,
            metrics=self._metrics,
            run_config=RunConfig(
                max_workers=max(1, int(eval_settings.max_workers)),
                timeout=int(eval_settings.request_timeout),
                max_retries=2,
            ),
            raise_exceptions=False,
        )
        
        # Simpan ke DataFrame
        df = result.to_pandas()
        return df

    def save_report(self, df: pd.DataFrame, filename: str = "ragas_report.csv"):
        """Simpan laporan evaluasi ke folder hasil."""
        import os
        if not os.path.exists(self._results_dir):
            os.makedirs(self._results_dir)
            
        report_path = os.path.join(self._results_dir, filename)
        df.to_csv(report_path, index=False)
        logger.info(f"Report saved to {report_path}")
        return report_path

# TODO: Tambahkan threshold guardrail (fail build jika metrik < threshold)
