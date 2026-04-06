# WHY: File ini menjadi orkestrator tunggal evaluasi agar alur run tetap
# konsisten lintas mode (normal, skip metric, local proxy).
# WARNING: Ubah default CLI hanya jika README dan artefak operasional ikut disinkronkan.
# Ref: apps/evaluation/README.md

# =======
# Imports
# =======

import argparse
import sys
from pathlib import Path

from .api_client import (
    check_backend_health,
    query_all,
    split_results,
)
from .constants import RESULTS_DIR
from .metrics import (
    evaluate_negative_rejection,
    run_local_faithfulness_proxy,
    run_local_relevancy_proxy,
    run_bertscore_evaluation,
    run_deepeval_evaluation,
)
from .reporting import export_results, print_summary
from .utils import (
    build_deepeval_model,
    has_valid_deepeval_scores,
    load_dataset,
    parse_model_candidates,
)


# ==================
# CLI Configuration
# ==================


def build_parser() -> argparse.ArgumentParser:
    # WHY: Parser dipusatkan agar kontrak CLI tidak tersebar di beberapa lokasi.
    """Bangun parser CLI untuk seluruh opsi evaluasi."""
    parser = argparse.ArgumentParser(
        description="Evaluasi Performa Sistem Tanya Jawab Al-Qur'an (RAG)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Contoh:
  python run_evaluation.py
  python run_evaluation.py --api-url http://localhost:8000
  python run_evaluation.py --skip-deepeval
  python run_evaluation.py --skip-bertscore
  python run_evaluation.py --eval-model gemini/gemini-2.0-flash
        """,
    )
    parser.add_argument(
        "--api-url",
        default="http://localhost:8000",
        help="URL backend API (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--dataset",
        default=str(Path(__file__).resolve().parents[1] / "eval_dataset.json"),
        help="Path file dataset evaluasi (default: eval_dataset.json)",
    )
    parser.add_argument(
        "--auth-token",
        default=None,
        help="Firebase auth token (jika AUTH_ENABLED=true)",
    )
    parser.add_argument(
        "--eval-model",
        default="gemini/gemini-2.0-flash",
        help="Model LLM untuk DeepEval (default: gemini/gemini-2.0-flash)",
    )
    parser.add_argument(
        "--eval-model-fallbacks",
        default="",
        help=(
            "Daftar fallback model DeepEval (pisahkan koma). "
            "Jika kosong, gunakan fallback open-source default."
        ),
    )
    parser.add_argument(
        "--skip-deepeval",
        action="store_true",
        help="Lewati evaluasi DeepEval (hanya BERTScore + Rejection)",
    )
    parser.add_argument(
        "--skip-bertscore",
        action="store_true",
        help="Lewati evaluasi BERTScore",
    )
    parser.add_argument(
        "--output-dir",
        default=str(RESULTS_DIR),
        help="Direktori output CSV (default: results/)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Jumlah referensi retrieval yang diminta ke backend (default: 3)",
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=0,
        help="Batasi jumlah kasus dari dataset (0 = semua)",
    )
    parser.add_argument(
        "--query-delay-seconds",
        type=float,
        default=0.0,
        help="Jeda antar request API saat query dataset (detik)",
    )
    parser.add_argument(
        "--deepeval-delay-seconds",
        type=float,
        default=0.0,
        help="Jeda antar kasus DeepEval (detik)",
    )
    parser.add_argument(
        "--local-metrics-only",
        action="store_true",
        help=(
            "Gunakan proxy metrik lokal untuk Faithfulness/Relevancy "
            "tanpa memanggil evaluator eksternal (anti rate-limit token)."
        ),
    )
    return parser


def print_header(args: argparse.Namespace) -> None:
    # WHY: Header konfigurasi membantu audit cepat parameter run sebelum eksekusi.
    """Cetak ringkasan konfigurasi eksekusi di awal run."""
    print("=" * 70)
    print("  EVALUASI SISTEM TANYA JAWAB AL-QUR'AN BERBASIS RAG")
    print("=" * 70)
    print(f"  API URL       : {args.api_url}")
    print(f"  Dataset       : {args.dataset}")
    print(f"  Eval Model    : {args.eval_model}")
    print(f"  DeepEval      : {'Dilewati' if args.skip_deepeval else 'Aktif'}")
    print(f"  BERTScore     : {'Dilewati' if args.skip_bertscore else 'Aktif'}")
    print(f"  Top-K         : {args.top_k}")
    print(f"  MaxCases      : {'ALL' if args.max_cases == 0 else args.max_cases}")
    print(f"  Query Delay   : {args.query_delay_seconds}s")
    print(f"  DeepEval Delay: {args.deepeval_delay_seconds}s")
    print(f"  Local Metrics : {'Aktif' if args.local_metrics_only else 'Nonaktif'}")
    print(f"  Output        : {args.output_dir}")
    print("=" * 70)


def run_deepeval_with_fallbacks(args: argparse.Namespace, positive: list[dict]) -> dict:
    # WHY: Fallback berurutan menjaga run tetap lanjut saat model evaluator utama gagal.
    """Jalankan DeepEval berurutan dengan fallback model evaluator."""
    model_candidates = parse_model_candidates(
        args.eval_model,
        args.eval_model_fallbacks,
    )

    print("\n  Kandidat model DeepEval (berurutan):")
    for idx, candidate in enumerate(model_candidates, 1):
        print(f"    {idx}. {candidate}")

    last_result: dict = {}
    selected_model: str | None = None

    for candidate in model_candidates:
        try:
            deepeval_model, reason = build_deepeval_model(candidate)
        except BaseException as e:
            print(f"\n[!] Gagal menyiapkan model {candidate}: {e}")
            continue
        if deepeval_model is None:
            print(f"\n[!] Lewati {candidate}: {reason}")
            continue

        print(f"\n  Mencoba DeepEval dengan model: {candidate}")
        candidate_result = run_deepeval_evaluation(
            positive,
            deepeval_model,
            candidate,
            sleep_seconds=args.deepeval_delay_seconds,
        )
        last_result = candidate_result

        if has_valid_deepeval_scores(candidate_result):
            selected_model = candidate
            print(f"\n  DeepEval valid dengan model: {candidate}")
            if selected_model:
                print(f"\n  Model DeepEval terpilih: {selected_model}")
            return candidate_result

        print(
            "\n  DeepEval belum valid (skor kosong/N/A dominan), "
            f"lanjut fallback model berikutnya dari {candidate}."
        )

    print(
        "\n[!] Semua kandidat model DeepEval gagal menghasilkan skor valid. "
        "Gunakan hasil ini untuk diagnosis, lalu patch dan rerun."
    )
    proxy = run_local_relevancy_proxy(positive)
    if proxy.get("details"):
        print(
            "  Fallback local relevancy proxy aktif: "
            f"{proxy.get('avg_score', 0):.4f}"
        )
    last_result["local_relevancy_proxy"] = proxy
    return last_result


def main() -> None:
    # WHY: Entrypoint tunggal menjaga urutan: health -> query -> scoring -> export.
    """Entrypoint evaluasi: health check, query, scoring, dan ekspor laporan."""
    parser = build_parser()
    args = parser.parse_args()

    print_header(args)

    print("\n[1/5] Memeriksa koneksi ke backend...")
    try:
        hd = check_backend_health(args.api_url)
        print(f"  Status : {hd.get('status', '?')}")
        print(f"  Versi  : {hd.get('version', '?')}")
    except Exception as e:
        print(f"  GAGAL terhubung: {e}")
        print("  Pastikan backend berjalan (docker compose up / uvicorn)")
        sys.exit(1)

    print("\n[2/5] Memuat dataset evaluasi...")
    try:
        dataset = load_dataset(args.dataset)
    except FileNotFoundError:
        print(f"  Dataset tidak ditemukan: {args.dataset}")
        sys.exit(1)

    print("\n[3/5] Menjalankan query ke backend API...")
    all_results = query_all(
        dataset,
        args.api_url,
        args.auth_token,
        request_delay_seconds=args.query_delay_seconds,
        top_k=args.top_k,
        max_cases=args.max_cases,
    )

    positive, negative, errors = split_results(all_results)
    print(
        f"\n  Ringkasan query: "
        f"{len(positive)} positif, {len(negative)} negatif, {len(errors)} error"
    )
    if not negative:
        print(
            "  Catatan: dataset/subset ini tidak memuat kasus negatif; "
            "Negative Rejection akan ditandai N/A."
        )

    print("\n[4/5] Menjalankan evaluasi metrik...")
    deepeval_results: dict = {}
    bertscore_results: dict = {}

    if args.local_metrics_only and positive:
        local_faithfulness = run_local_faithfulness_proxy(positive)
        local_relevancy = run_local_relevancy_proxy(positive)
        deepeval_results = {
            "avg_faithfulness": local_faithfulness.get("avg_score", 0.0),
            "avg_answer_relevancy": local_relevancy.get("avg_score", 0.0),
            "total_evaluated": len(positive),
            "faithfulness_scores": [
                row.get("local_faithfulness", 0.0)
                for row in local_faithfulness.get("details", [])
            ],
            "relevancy_scores": [
                row.get("local_relevancy", 0.0)
                for row in local_relevancy.get("details", [])
            ],
            "details": [],
            "metric_source": "local_proxy",
            "local_faithfulness_proxy": local_faithfulness,
            "local_relevancy_proxy": local_relevancy,
        }
        print("\n  Local metrics aktif: Faithfulness/Relevancy dihitung via proxy lokal.")
    elif not args.skip_deepeval and positive:
        deepeval_results = run_deepeval_with_fallbacks(args, positive)
        if not has_valid_deepeval_scores(deepeval_results):
            local_faithfulness = run_local_faithfulness_proxy(positive)
            local_relevancy = run_local_relevancy_proxy(positive)
            deepeval_results.update({
                "avg_faithfulness": local_faithfulness.get("avg_score", 0.0),
                "avg_answer_relevancy": local_relevancy.get("avg_score", 0.0),
                "total_evaluated": len(positive),
                "metric_source": "local_proxy_fallback",
                "local_faithfulness_proxy": local_faithfulness,
                "local_relevancy_proxy": local_relevancy,
            })
            print(
                "\n  DeepEval eksternal tidak valid; "
                "otomatis fallback ke metrik proxy lokal."
            )
    elif args.skip_deepeval:
        print("\n  DeepEval: dilewati (--skip-deepeval)")

    if not args.skip_bertscore and positive:
        bertscore_results = run_bertscore_evaluation(positive)
    elif args.skip_bertscore:
        print("\n  BERTScore: dilewati (--skip-bertscore)")

    rejection_results = evaluate_negative_rejection(negative)

    print("\n[5/5] Menyusun laporan...")
    print_summary(deepeval_results, bertscore_results, rejection_results, all_results)

    output_dir = Path(args.output_dir)
    export_results(
        all_results,
        deepeval_results,
        bertscore_results,
        rejection_results,
        output_dir,
    )

    print("\nEvaluasi selesai.")
