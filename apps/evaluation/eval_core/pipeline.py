"""
Why: File ini mengotomatisasi konversi format data dan eksekusi framework Ragas secara programatik.
Kegunaan & Manfaat: Menyediakan orkestrator terpusat (RagasEvaluator) untuk menjalankan evaluasi, menangani retry jika ada error metrik, menyimpan laporan CSV, dan memvalidasi guardrail kualitas.

Referensi & Dependensi:
- Ragas Evaluate API: https://docs.ragas.io/en/latest/concepts/evaluating.html
- Pandas DataFrame: https://pandas.pydata.org/docs/
"""

import json
import logging
import time
from copy import deepcopy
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
        """
        Inisialisasi objek pengevaluasi dengan memuat metrik dasar dan konfigurasi direktori laporan.
        Tujuan: Memastikan kontrak pemanggilan pustaka metrik aktif (`ACTIVE_RAGAS_METRICS`) terikat kuat sejak siklus pembuatan objek dimulai.
        """
        self._metrics = init_metrics()
        ensure_active_metrics_contract(self._metrics)
        self._results_dir = eval_settings.eval_output_dir
        
    def _load_json_data(self, file_path: str) -> List[Dict[str, Any]]:
        """Memuat dataset dari file JSON lokal. Tujuan: Memisahkan parsing file dari logika evaluasi utama."""
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def format_as_ragas_dataset(self, test_results: List[Dict[str, Any]]) -> Dataset:
        """
        Mentransformasikan struktur data list dictionary mentah menjadi bentuk objek Dataset HuggingFace yang siap dikonsumsi oleh Ragas.
        Tujuan: Menyelaraskan pemetaan kunci field bahasa Indonesia (pertanyaan, jawaban_llm) ke dalam kunci field bahasa Inggris standar Ragas (question, answer).
        """
        formatted_data = {
            "question": [item["pertanyaan"] for item in test_results],
            "answer": [item["jawaban_llm"] for item in test_results],
            "contexts": [item.get("contexts", []) for item in test_results],
            "ground_truth": [item["ground_truth"] for item in test_results]
        }
        return Dataset.from_dict(formatted_data)

    def _build_run_config(
        self,
        *,
        max_workers: int | None = None,
        max_retries: int | None = None,
    ) -> RunConfig:
        """
        Membangun konfigurasi eksekusi Ragas.
        Tujuan: Menyesuaikan parameter konkurensi dan timeout agar evaluasi stabil (terutama saat rate limit ketat).
        """
        return RunConfig(
            max_workers=max(1, int(max_workers or eval_settings.max_workers)),
            timeout=int(eval_settings.request_timeout),
            max_retries=max(1, int(max_retries or eval_settings.ragas_max_retries)),
            max_wait=max(1, int(eval_settings.ragas_max_wait_seconds)),
            log_tenacity=bool(eval_settings.ragas_log_tenacity),
        )

    def _evaluate_dataset(self, dataset: Dataset, metrics) -> pd.DataFrame:
        """
        Menjalankan fungsi evaluate Ragas secara internal.
        Tujuan: Membungkus panggilan library Ragas menjadi dataframe Pandas yang mudah dianalisis.
        """
        result = evaluate(
            dataset=dataset,
            metrics=metrics,
            run_config=self._build_run_config(),
            raise_exceptions=False,
        )
        return result.to_pandas()

    def _collect_missing_metric_cells(self, df: pd.DataFrame) -> dict[int, list[str]]:
        """
        Mendeteksi sel kosong (NaN) hasil evaluasi.
        Tujuan: Menemukan baris/metrik yang gagal dieksekusi karena timeout atau error LLM Ragas.
        """
        missing: dict[int, list[str]] = {}
        for metric_name in ACTIVE_RAGAS_METRICS:
            if metric_name not in df.columns:
                continue
            series = pd.to_numeric(df[metric_name], errors="coerce")
            for row_idx, value in series.items():
                if pd.isna(value):
                    missing.setdefault(int(row_idx), []).append(metric_name)
        return missing

    def _rescore_single_row(
        self,
        test_result: Dict[str, Any],
        metric_names: list[str],
    ) -> dict[str, float]:
        """
        Mengevaluasi ulang satu baris data tertentu.
        Tujuan: Melakukan perbaikan (repair) khusus pada sel yang kosong tanpa mengulang seluruh dataset.
        """
        wanted = set(metric_names)
        metrics = [
            metric for metric in self._metrics
            if getattr(metric, "name", metric.__class__.__name__.lower()) in wanted
        ]
        if not metrics:
            return {}

        dataset = self.format_as_ragas_dataset(
            [self._prepare_repair_payload(test_result, metric_names)]
        )
        result = evaluate(
            dataset=dataset,
            metrics=metrics,
            run_config=self._build_run_config(
                max_workers=1,
                max_retries=max(
                    int(eval_settings.ragas_max_retries),
                    int(eval_settings.eval_metric_repair_max_retries),
                ),
            ),
            raise_exceptions=False,
        )
        row = result.to_pandas().iloc[0].to_dict()
        return {
            metric_name: float(row[metric_name])
            for metric_name in metric_names
            if metric_name in row and pd.notna(row[metric_name])
        }

    def _prepare_repair_payload(
        self,
        test_result: Dict[str, Any],
        metric_names: list[str],
    ) -> Dict[str, Any]:
        """
        Menyesuaikan payload sebelum retry.
        Tujuan: Memotong (truncate) konteks jika terlalu panjang agar tidak terkena token limit berulang kali saat repair.
        """
        repaired = deepcopy(test_result)
        contexts = list(repaired.get("contexts") or [])
        if not contexts:
            return repaired

        if "context_precision" in metric_names:
            repaired["contexts"] = [
                str(context).strip()[:420]
                for context in contexts[:1]
                if str(context).strip()
            ]
        elif "faithfulness" in metric_names:
            repaired["contexts"] = [
                str(context).strip()[:520]
                for context in contexts[:2]
                if str(context).strip()
            ]
        return repaired

    def _repair_missing_metric_scores(
        self,
        df: pd.DataFrame,
        test_results: List[Dict[str, Any]],
    ) -> pd.DataFrame:
        """
        Mengulang evaluasi pada sel kosong secara otomatis.
        Tujuan: Meningkatkan completion rate (coverage) evaluasi agar rapor akhir lebih representatif.
        """
        if not bool(eval_settings.eval_metric_repair_enabled):
            return df

        repair_passes = max(0, int(eval_settings.eval_metric_repair_passes))
        if repair_passes <= 0:
            return df

        delay_seconds = max(0.0, float(eval_settings.eval_metric_repair_delay_seconds))
        for repair_round in range(repair_passes):
            missing = self._collect_missing_metric_cells(df)
            if not missing:
                return df

            logger.warning(
                "Detected %d row(s) with missing metric scores after RAGAS run. "
                "Starting repair pass %d/%d.",
                len(missing),
                repair_round + 1,
                repair_passes,
            )
            repaired_any = False
            for row_idx, metric_names in missing.items():
                if row_idx >= len(test_results):
                    continue
                try:
                    patched = self._rescore_single_row(test_results[row_idx], metric_names)
                except Exception as error:
                    logger.warning(
                        "Metric repair failed for row=%d metrics=%s detail=%s",
                        row_idx,
                        metric_names,
                        error,
                    )
                    continue

                for metric_name, value in patched.items():
                    df.at[row_idx, metric_name] = value
                    repaired_any = True

                if delay_seconds > 0:
                    time.sleep(delay_seconds)

            if not repaired_any:
                break

        unresolved = self._collect_missing_metric_cells(df)
        if unresolved:
            logger.warning(
                "Metric repair selesai dengan skor yang masih kosong pada row(s): %s",
                sorted(unresolved),
            )
        return df

    def run_evaluation(self, test_results: List[Dict[str, Any]]) -> pd.DataFrame:
        """
        Eksekusi evaluasi metrik Ragas pada data test.
        Tujuan: Entrypoint orkestrator yang merangkai load, evaluate, dan otomatis repair jika ada NaN.
        """
        logger.info("Starting Ragas evaluation pipeline...")
        
        dataset = self.format_as_ragas_dataset(test_results)
        df = self._evaluate_dataset(dataset, self._metrics)
        return self._repair_missing_metric_scores(df, test_results)

    def save_report(self, df: pd.DataFrame, filename: str = "ragas_report.csv"):
        """
        Menyimpan laporan evaluasi ke folder hasil.
        Tujuan: Menghasilkan artefak CSV yang persisten untuk analisis historis/regresi.
        """
        import os
        if not os.path.exists(self._results_dir):
            os.makedirs(self._results_dir)
            
        report_path = os.path.join(self._results_dir, filename)
        df.to_csv(report_path, index=False)
        logger.info(f"Report saved to {report_path}")
        return report_path

    def validate_metric_guardrail(self, df: pd.DataFrame) -> None:
        """
        Fail-fast bila rata-rata metrik inti turun di bawah ambang minimum.
        Tujuan: Mencegah regresi (penurunan kualitas jawaban LLM) agar tidak luput dari pantauan di pipeline CI/CD.
        """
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
        """
        Ringkasan metrik inti untuk output report yang konsisten.
        Tujuan: Menghasilkan rekap agregat coverage dan rata-rata skor per metrik untuk dicetak ke CLI.
        """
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
        """
        Kelompokkan kasus gagal per metrik inti untuk loop optimasi berbasis RAGAS.
        Tujuan: Menyediakan panduan actionable berdasarkan metrik mana yang paling butuh perbaikan.
        """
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