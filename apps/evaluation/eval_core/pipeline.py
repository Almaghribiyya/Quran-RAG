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

from eval_core.metrics import (
    ACTIVE_RAGAS_METRICS,
    ensure_active_metrics_contract,
    init_metrics,
)
from eval_core.constants import eval_settings

logger = logging.getLogger(__name__)

class RagasEvaluator:
    """Orkestrator untuk menjalankan evaluasi Ragas secara bertahap."""

    def __init__(self):
        self._metrics = init_metrics()
        ensure_active_metrics_contract(self._metrics)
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
                max_retries=max(1, int(eval_settings.ragas_max_retries)),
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

    def validate_metric_guardrail(self, df: pd.DataFrame) -> None:
        """Fail-fast bila rata-rata metrik inti turun di bawah ambang minimum."""
        if not eval_settings.enforce_metric_guardrail:
            logger.info("Metric guardrail dinonaktifkan (enforce_metric_guardrail=false).")
            return

        thresholds = {
            "faithfulness": float(eval_settings.min_faithfulness),
            "answer_relevancy": float(eval_settings.min_answer_relevancy),
            "context_precision": float(eval_settings.min_context_precision),
        }

        failures: list[str] = []
        for metric_name in ACTIVE_RAGAS_METRICS:
            if metric_name not in df.columns:
                failures.append(f"{metric_name}=missing_column")
                continue
            series = pd.to_numeric(df[metric_name], errors="coerce")
            if series.notna().sum() == 0:
                failures.append(f"{metric_name}=no_valid_score")
                continue
            avg_score = float(series.mean())
            if avg_score < thresholds.get(metric_name, 0.0):
                failures.append(
                    f"{metric_name}={avg_score:.4f} < {thresholds[metric_name]:.4f}"
                )

        if failures:
            raise RuntimeError(
                "Guardrail metrik gagal: " + "; ".join(failures)
            )

    def build_core_metric_summary(self, df: pd.DataFrame) -> dict[str, dict[str, float | int | None]]:
        """Ringkasan metrik inti untuk output report yang konsisten."""
        total_rows = len(df)
        summary: dict[str, dict[str, float | int | None]] = {}
        for metric_name in ACTIVE_RAGAS_METRICS:
            if metric_name not in df.columns:
                summary[metric_name] = {
                    "avg": None,
                    "coverage": 0,
                    "total": total_rows,
                }
                continue
            series = pd.to_numeric(df[metric_name], errors="coerce")
            coverage = int(series.notna().sum())
            avg = float(series.mean()) if coverage else None
            summary[metric_name] = {
                "avg": avg,
                "coverage": coverage,
                "total": total_rows,
            }
        return summary

    def build_ragas_optimization_buckets(self, df: pd.DataFrame) -> dict[str, dict[str, object]]:
        """Kelompokkan kasus gagal per metrik inti untuk loop optimasi berbasis RAGAS."""
        thresholds = {
            "faithfulness": float(eval_settings.min_faithfulness),
            "answer_relevancy": float(eval_settings.min_answer_relevancy),
            "context_precision": float(eval_settings.min_context_precision),
        }
        recommendations = {
            "faithfulness": (
                "Perbaiki alignment klaim-ke-konteks (batasi klaim baru, "
                "perketat validasi referensi di post-processing)."
            ),
            "answer_relevancy": (
                "Perbaiki adaptive rewrite/decompose query ambigu agar intent "
                "retrieval lebih selaras dengan pertanyaan user."
            ),
            "context_precision": (
                "Perbaiki ranking dense retrieval, overfetch selektif, dan penataan "
                "konteks agar evidence utama lebih presisi."
            ),
        }

        buckets: dict[str, dict[str, object]] = {}
        for metric_name in ACTIVE_RAGAS_METRICS:
            if metric_name not in df.columns:
                buckets[metric_name] = {
                    "threshold": thresholds[metric_name],
                    "failed_rows": [],
                    "failed_count": 0,
                    "recommendation": recommendations[metric_name],
                }
                continue

            series = pd.to_numeric(df[metric_name], errors="coerce")
            failed_rows = [
                int(idx) for idx, value in series.items()
                if pd.notna(value) and float(value) < thresholds[metric_name]
            ]
            buckets[metric_name] = {
                "threshold": thresholds[metric_name],
                "failed_rows": failed_rows,
                "failed_count": len(failed_rows),
                "recommendation": recommendations[metric_name],
            }
        return buckets
