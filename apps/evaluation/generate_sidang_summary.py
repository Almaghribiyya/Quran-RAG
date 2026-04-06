"""Bangun ringkasan metrik sidang dari artefak evaluasi terbaru.

Skrip ini sengaja ringan (tanpa dependency eksternal) agar bisa dipakai cepat
menjelang presentasi. Ia membaca file CSV terbaru di `apps/evaluation/results/`
dan menghasilkan markdown ringkas siap tempel ke laporan/presentasi.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path
from statistics import mean

DEFAULT_RESULTS_DIR = Path("apps/evaluation/results")
DEFAULT_OUTPUT_FILE = Path("docs/reports/ringkasan_sidang_terkonsolidasi.md")


def _to_float(value: str) -> float | None:
    try:
        if value is None:
            return None
        text = str(value).strip()
        if text == "":
            return None
        return float(text)
    except ValueError:
        return None


def _latest_files(results_dir: Path, pattern: str, limit: int = 2) -> list[Path]:
    return sorted(
        results_dir.glob(pattern),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )[:limit]


def _summarize_uat(csv_file: Path) -> dict[str, str]:
    rows: list[dict[str, str]] = []
    with csv_file.open("r", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        rows = list(reader)

    if not rows:
        return {
            "rows": "0",
            "avg_text_consistency": "N/A",
            "avg_reference_consistency": "N/A",
            "rejection_consistent_rate": "N/A",
            "error_runs": "0",
        }

    text_consistency = [
        value
        for value in (_to_float(row.get("text_consistency_ratio", "")) for row in rows)
        if value is not None
    ]
    ref_consistency = [
        value
        for value in (
            _to_float(row.get("reference_consistency_jaccard", "")) for row in rows
        )
        if value is not None
    ]
    rejection_flags = [
        row.get("rejection_consistent", "").strip().lower() for row in rows
    ]
    error_runs = sum(
        1
        for row in rows
        if row.get("run_error", "").strip()
    )

    rejection_consistent_total = sum(
        1 for value in rejection_flags if value in {"1", "true", "yes"}
    )
    rejection_denominator = sum(
        1 for value in rejection_flags if value in {"1", "true", "yes", "0", "false", "no"}
    )

    return {
        "rows": str(len(rows)),
        "avg_text_consistency": f"{mean(text_consistency):.4f}" if text_consistency else "N/A",
        "avg_reference_consistency": f"{mean(ref_consistency):.4f}" if ref_consistency else "N/A",
        "rejection_consistent_rate": (
            f"{(rejection_consistent_total / rejection_denominator) * 100:.2f}%"
            if rejection_denominator > 0
            else "N/A"
        ),
        "error_runs": str(error_runs),
    }


def build_summary_markdown(results_dir: Path) -> str:
    uat_files = _latest_files(results_dir, "uat_semi_automated_*.csv", limit=2)

    lines: list[str] = []
    lines.append("# Ringkasan Sidang Terkonsolidasi")
    lines.append("")
    lines.append(f"- Dibuat otomatis: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- Sumber artefak: `{results_dir.as_posix()}`")
    lines.append("")

    if not uat_files:
        lines.append("## UAT Semi-Otomatis")
        lines.append("")
        lines.append("Belum ditemukan file `uat_semi_automated_*.csv`.")
        return "\n".join(lines) + "\n"

    lines.append("## UAT Semi-Otomatis (2 Terbaru)")
    lines.append("")
    lines.append("| File | Jumlah Baris | Avg Text Consistency | Avg Reference Consistency | Rejection Consistent | Error Runs |")
    lines.append("|------|--------------|----------------------|---------------------------|----------------------|------------|")

    for file_path in uat_files:
        summary = _summarize_uat(file_path)
        lines.append(
            "| "
            + file_path.name
            + " | "
            + summary["rows"]
            + " | "
            + summary["avg_text_consistency"]
            + " | "
            + summary["avg_reference_consistency"]
            + " | "
            + summary["rejection_consistent_rate"]
            + " | "
            + summary["error_runs"]
            + " |"
        )

    lines.append("")
    lines.append("## Catatan Presentasi")
    lines.append("")
    lines.append("- Gunakan nilai `Avg Text Consistency` untuk menjelaskan stabilitas wording jawaban.")
    lines.append("- Gunakan nilai `Avg Reference Consistency` untuk menunjukkan kestabilan sitasi ayat.")
    lines.append("- `Rejection Consistent` menunjukkan konsistensi penolakan pertanyaan di luar domain.")
    lines.append("- Jika `Error Runs` > 0, tampilkan penyebab pada kolom `run_error` di CSV asli.")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate ringkasan sidang dari artefak evaluasi terbaru."
    )
    parser.add_argument(
        "--results-dir",
        default=str(DEFAULT_RESULTS_DIR),
        help="Direktori hasil evaluasi (default: apps/evaluation/results)",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_FILE),
        help="Path markdown output (default: docs/reports/ringkasan_sidang_terkonsolidasi.md)",
    )

    args = parser.parse_args()
    results_dir = Path(args.results_dir)
    output_file = Path(args.output)

    if not results_dir.exists():
        raise FileNotFoundError(f"Direktori hasil tidak ditemukan: {results_dir}")

    markdown = build_summary_markdown(results_dir)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(markdown, encoding="utf-8")
    print(f"Ringkasan tersimpan di: {output_file.as_posix()}")


if __name__ == "__main__":
    main()
