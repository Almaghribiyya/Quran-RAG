#!/usr/bin/env python3
"""
Ablation study untuk similarity threshold RAG.

Menjalankan evaluasi pada beberapa nilai threshold lalu merangkum:
- BERTScore F1
- Negative Rejection Rate
- Rata-rata waktu respons

Default: skip DeepEval (hemat kuota & waktu, sesuai kondisi free-tier).
"""

from __future__ import annotations

import argparse
import csv
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import httpx

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "evaluation"
RESULTS_DIR = EVAL_DIR / "results"
BACKEND_DIR = ROOT / "backend"


@dataclass
class AblationRow:
    threshold: float
    bertscore_f1: str
    rejection_rate: str
    avg_response_time: str
    summary_csv: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ablation study similarity threshold")
    parser.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=[0.70, 0.75, 0.80, 0.85],
        help="Daftar threshold yang diuji",
    )
    parser.add_argument(
        "--dataset",
        default=str(EVAL_DIR / "eval_dataset.json"),
        help="Path dataset evaluasi",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8001,
        help="Port backend sementara untuk ablation",
    )
    parser.add_argument(
        "--skip-deepeval",
        action="store_true",
        help="Lewati DeepEval.",
    )
    parser.add_argument(
        "--skip-bertscore",
        action="store_true",
        help="Lewati BERTScore.",
    )
    parser.add_argument(
        "--timeout-startup",
        type=int,
        default=240,
        help="Timeout startup backend per threshold (detik)",
    )
    return parser.parse_args()


def wait_for_health(api_url: str, timeout_sec: int) -> None:
    deadline = time.time() + timeout_sec
    last_err = ""
    while time.time() < deadline:
        try:
            response = httpx.get(f"{api_url}/health", timeout=10)
            if response.status_code == 200:
                return
            last_err = f"HTTP {response.status_code}"
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
        time.sleep(2)

    raise TimeoutError(f"Backend tidak ready: {last_err}")


def find_latest_summary_csv(since_ts: float) -> Path:
    candidates = sorted(
        RESULTS_DIR.glob("ringkasan_metrik_*.csv"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )

    for path in candidates:
        if path.stat().st_mtime >= since_ts:
            return path

    raise FileNotFoundError("ringkasan_metrik_*.csv baru tidak ditemukan")


def read_metric(summary_csv: Path, metric_name: str) -> str:
    with summary_csv.open(encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            if row.get("Metrik", "").strip() == metric_name:
                return row.get("Nilai", "")
    return ""


def build_eval_command(python_exec: str, api_url: str, dataset: str, skip_deepeval: bool, run_bertscore: bool) -> list[str]:
    command = [
        python_exec,
        str(EVAL_DIR / "run_evaluation.py"),
        "--api-url",
        api_url,
        "--dataset",
        dataset,
    ]

    if skip_deepeval:
        command.append("--skip-deepeval")

    if not run_bertscore:
        command.append("--skip-bertscore")

    return command


def terminate_process(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return

    try:
        if os.name == "nt":
            proc.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            proc.terminate()
        proc.wait(timeout=20)
    except Exception:  # noqa: BLE001
        proc.kill()


def run_ablation_for_threshold(
    threshold: float,
    python_exec: str,
    api_url: str,
    dataset: str,
    skip_deepeval: bool,
    run_bertscore: bool,
    startup_timeout: int,
) -> AblationRow:
    env = os.environ.copy()
    env["AUTH_ENABLED"] = "false"
    env["SIMILARITY_THRESHOLD"] = f"{threshold:.2f}"

    backend_cmd = [
        python_exec,
        "-m",
        "uvicorn",
        "app.main:app",
        "--host",
        "0.0.0.0",
        "--port",
        api_url.split(":")[-1],
    ]

    backend_proc = subprocess.Popen(
        backend_cmd,
        cwd=str(BACKEND_DIR),
        env=env,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
    )

    try:
        wait_for_health(api_url, startup_timeout)

        eval_start = time.time()
        eval_cmd = build_eval_command(
            python_exec=python_exec,
            api_url=api_url,
            dataset=dataset,
            skip_deepeval=skip_deepeval,
            run_bertscore=run_bertscore,
        )

        result = subprocess.run(eval_cmd, cwd=str(EVAL_DIR), env=env, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"run_evaluation gagal (exit {result.returncode})")

        summary_csv = find_latest_summary_csv(eval_start)
        row = AblationRow(
            threshold=threshold,
            bertscore_f1=read_metric(summary_csv, "BERTScore F1 (rata-rata)"),
            rejection_rate=read_metric(summary_csv, "Negative Rejection Rate"),
            avg_response_time=read_metric(summary_csv, "Rata-rata Waktu Respons"),
            summary_csv=str(summary_csv),
        )
        return row
    finally:
        terminate_process(backend_proc)


def save_ablation_rows(rows: Iterable[AblationRow]) -> Path:
    out_path = RESULTS_DIR / f"ablation_threshold_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "threshold",
            "bertscore_f1",
            "negative_rejection_rate",
            "avg_response_time",
            "summary_csv",
        ])

        for row in rows:
            writer.writerow([
                f"{row.threshold:.2f}",
                row.bertscore_f1,
                row.rejection_rate,
                row.avg_response_time,
                row.summary_csv,
            ])

    return out_path


def main() -> int:
    args = parse_args()
    python_exec = sys.executable
    api_url = f"http://localhost:{args.port}"

    print("=" * 70)
    print("Ablation Study Similarity Threshold")
    print("=" * 70)
    print(f"Thresholds      : {args.thresholds}")
    print(f"Dataset         : {args.dataset}")
    print(f"API URL         : {api_url}")
    print(f"Skip DeepEval   : {args.skip_deepeval}")
    print(f"Skip BERTScore  : {args.skip_bertscore}")
    print("=" * 70)

    rows: list[AblationRow] = []

    for idx, threshold in enumerate(args.thresholds, 1):
        print(f"\n[{idx}/{len(args.thresholds)}] Threshold={threshold:.2f}")
        row = run_ablation_for_threshold(
            threshold=threshold,
            python_exec=python_exec,
            api_url=api_url,
            dataset=args.dataset,
            skip_deepeval=args.skip_deepeval,
            run_bertscore=not args.skip_bertscore,
            startup_timeout=args.timeout_startup,
        )
        rows.append(row)
        print(
            f"  -> F1={row.bertscore_f1 or '-'} | "
            f"Reject={row.rejection_rate or '-'} | "
            f"AvgResp={row.avg_response_time or '-'}"
        )

    output = save_ablation_rows(rows)
    print("\nSelesai. Hasil ablation:")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
