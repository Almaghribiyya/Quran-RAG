#!/usr/bin/env python3
"""
A/B evaluation runner untuk membandingkan dua varian sistem QA Al-Qur'an.

Contoh penggunaan:
  python run_ab_evaluation.py --api-url-a http://127.0.0.1:8001 --api-url-b http://127.0.0.1:8002
  python run_ab_evaluation.py --skip-deepeval --skip-bertscore
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path

from eval_core.api_client import check_backend_health, query_all, split_results
from eval_core.constants import RESULTS_DIR
from eval_core.metrics import (
    evaluate_negative_rejection,
    run_bertscore_evaluation,
    run_deepeval_evaluation,
)
from eval_core.reporting import export_results
from eval_core.utils import (
    build_deepeval_model,
    has_valid_deepeval_scores,
    load_dataset,
    parse_model_candidates,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="A/B Evaluation Sistem Tanya Jawab Al-Qur'an (RAG)",
    )
    parser.add_argument("--api-url-a", required=True, help="URL backend varian A")
    parser.add_argument("--api-url-b", required=True, help="URL backend varian B")
    parser.add_argument("--label-a", default="A", help="Label varian A")
    parser.add_argument("--label-b", default="B", help="Label varian B")
    parser.add_argument(
        "--dataset",
        default=str(Path(__file__).resolve().parent / "eval_dataset.json"),
        help="Path file dataset evaluasi",
    )
    parser.add_argument(
        "--auth-token-a",
        default=None,
        help="Firebase auth token untuk varian A (opsional)",
    )
    parser.add_argument(
        "--auth-token-b",
        default=None,
        help="Firebase auth token untuk varian B (opsional)",
    )
    parser.add_argument(
        "--eval-model",
        default="gemini/gemini-2.0-flash",
        help="Model LLM untuk DeepEval",
    )
    parser.add_argument(
        "--eval-model-fallbacks",
        default="",
        help="Daftar fallback model evaluator dipisahkan koma",
    )
    parser.add_argument(
        "--skip-deepeval",
        action="store_true",
        help="Lewati evaluasi DeepEval",
    )
    parser.add_argument(
        "--skip-bertscore",
        action="store_true",
        help="Lewati evaluasi BERTScore",
    )
    parser.add_argument(
        "--output-dir",
        default=str(RESULTS_DIR),
        help="Direktori output CSV",
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=0,
        help="Batasi jumlah kasus dari dataset (0 = semua)",
    )
    parser.add_argument(
        "--max-positive-deepeval",
        type=int,
        default=0,
        help="Batasi jumlah kasus positif untuk DeepEval (0 = semua)",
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
        "--top-k",
        type=int,
        default=3,
        help="Jumlah referensi retrieval yang diminta ke backend (default: 3)",
    )
    return parser


def _run_deepeval_with_fallbacks(
    positive: list[dict],
    primary_model: str,
    fallback_models_raw: str,
    sleep_seconds: float,
) -> dict:
    model_candidates = parse_model_candidates(primary_model, fallback_models_raw)
    last_result: dict = {}

    for candidate in model_candidates:
        try:
            deepeval_model, reason = build_deepeval_model(candidate)
        except BaseException as e:
            print(f"  [DeepEval] Gagal menyiapkan model {candidate}: {e}")
            continue
        if deepeval_model is None:
            print(f"  [DeepEval] Lewati {candidate}: {reason}")
            continue

        print(f"  [DeepEval] Coba model: {candidate}")
        result = run_deepeval_evaluation(
            positive,
            deepeval_model,
            candidate,
            sleep_seconds=sleep_seconds,
        )
        last_result = result

        if has_valid_deepeval_scores(result):
            print(f"  [DeepEval] Model valid: {candidate}")
            return result

        print("  [DeepEval] Skor belum valid, lanjut fallback berikutnya")

    return last_result


def _safe_avg_response_time(all_results: list[dict]) -> float:
    values = [r["waktu_respons"] for r in all_results if not r.get("error")]
    if not values:
        return 0.0
    return round(sum(values) / len(values), 4)


def _safe_success_rate(all_results: list[dict]) -> float:
    if not all_results:
        return 0.0

    correct = 0
    for row in all_results:
        should = row.get("should_answer", True)
        rejected = row.get("is_rejection", False)
        is_correct = (should and not rejected) or ((not should) and rejected)
        if is_correct and not row.get("error"):
            correct += 1

    return round(correct / len(all_results), 4)


def _extract_metrics(
    all_results: list[dict],
    deepeval_results: dict,
    bertscore_results: dict,
    rejection_results: dict,
) -> dict:
    return {
        "faithfulness": deepeval_results.get("avg_faithfulness"),
        "answer_relevancy": deepeval_results.get("avg_answer_relevancy"),
        "bertscore_f1": bertscore_results.get("avg_f1"),
        "negative_rejection": rejection_results.get("accuracy"),
        "avg_response_time": _safe_avg_response_time(all_results),
        "success_rate": _safe_success_rate(all_results),
    }


def _winner(higher_better: bool, value_a: float | None, value_b: float | None) -> str:
    if value_a is None and value_b is None:
        return "N/A"
    if value_a is None:
        return "B"
    if value_b is None:
        return "A"

    if value_a == value_b:
        return "Draw"

    if higher_better:
        return "A" if value_a > value_b else "B"
    return "A" if value_a < value_b else "B"


def _print_comparison(label_a: str, label_b: str, metrics_a: dict, metrics_b: dict) -> None:
    rows = [
        ("Faithfulness", metrics_a["faithfulness"], metrics_b["faithfulness"], True),
        (
            "Answer Relevancy",
            metrics_a["answer_relevancy"],
            metrics_b["answer_relevancy"],
            True,
        ),
        ("BERTScore F1", metrics_a["bertscore_f1"], metrics_b["bertscore_f1"], True),
        (
            "Negative Rejection",
            metrics_a["negative_rejection"],
            metrics_b["negative_rejection"],
            True,
        ),
        (
            "Avg Response Time (s)",
            metrics_a["avg_response_time"],
            metrics_b["avg_response_time"],
            False,
        ),
        ("Success Rate", metrics_a["success_rate"], metrics_b["success_rate"], True),
    ]

    print("\n" + "=" * 78)
    print(f"  RINGKASAN A/B: {label_a} vs {label_b}")
    print("=" * 78)
    print(f"  {'Metrik':30} {'A':>12} {'B':>12} {'Winner':>10}")
    print("-" * 78)

    for name, a_value, b_value, higher_better in rows:
        winner = _winner(higher_better, a_value, b_value)
        if winner == "A":
            winner = label_a
        elif winner == "B":
            winner = label_b

        a_text = "N/A" if a_value is None else f"{a_value:.4f}"
        b_text = "N/A" if b_value is None else f"{b_value:.4f}"

        print(f"  {name:30} {a_text:>12} {b_text:>12} {winner:>10}")


def _export_ab_summary(
    output_dir: Path,
    label_a: str,
    label_b: str,
    metrics_a: dict,
    metrics_b: dict,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = output_dir / f"ab_summary_{timestamp}.csv"

    rows = [
        ("faithfulness", True),
        ("answer_relevancy", True),
        ("bertscore_f1", True),
        ("negative_rejection", True),
        ("avg_response_time", False),
        ("success_rate", True),
    ]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", f"{label_a}", f"{label_b}", "winner"])
        for metric_name, higher_better in rows:
            value_a = metrics_a.get(metric_name)
            value_b = metrics_b.get(metric_name)
            winner = _winner(higher_better, value_a, value_b)
            if winner == "A":
                winner = label_a
            elif winner == "B":
                winner = label_b

            writer.writerow([
                metric_name,
                "N/A" if value_a is None else value_a,
                "N/A" if value_b is None else value_b,
                winner,
            ])

    return path


def evaluate_variant(
    label: str,
    api_url: str,
    dataset: list[dict],
    auth_token: str | None,
    skip_deepeval: bool,
    skip_bertscore: bool,
    eval_model: str,
    eval_model_fallbacks: str,
    output_dir: Path,
    query_delay_seconds: float,
    max_positive_deepeval: int,
    deepeval_delay_seconds: float,
    top_k: int,
) -> tuple[list[dict], dict, dict, dict, dict]:
    print("\n" + "=" * 78)
    print(f"  Menjalankan varian {label}: {api_url}")
    print("=" * 78)

    health = check_backend_health(api_url)
    print(f"  Health status: {health.get('status', '?')} | version: {health.get('version', '?')}")

    all_results = query_all(
        dataset,
        api_url,
        auth_token,
        request_delay_seconds=query_delay_seconds,
        top_k=top_k,
    )
    positive, negative, errors = split_results(all_results)

    print(
        f"  Ringkasan {label}: {len(positive)} positif, "
        f"{len(negative)} negatif, {len(errors)} error"
    )
    if not negative:
        print(
            "  Catatan: subset ini tanpa kasus negatif; "
            "Negative Rejection ditandai N/A untuk varian ini."
        )

    deepeval_results: dict = {}
    bertscore_results: dict = {}

    if not skip_deepeval and positive:
        deepeval_input = positive
        if max_positive_deepeval > 0:
            deepeval_input = positive[:max_positive_deepeval]
            print(
                f"  DeepEval dibatasi ke {len(deepeval_input)} kasus positif "
                f"(dari {len(positive)})"
            )

        deepeval_results = _run_deepeval_with_fallbacks(
            deepeval_input,
            eval_model,
            eval_model_fallbacks,
            sleep_seconds=deepeval_delay_seconds,
        )
    else:
        print("  DeepEval dilewati")

    if not skip_bertscore and positive:
        bertscore_results = run_bertscore_evaluation(positive)
    else:
        print("  BERTScore dilewati")

    rejection_results = evaluate_negative_rejection(negative)

    variant_output_dir = output_dir / f"ab_{label.lower()}"
    export_results(
        all_results,
        deepeval_results,
        bertscore_results,
        rejection_results,
        variant_output_dir,
    )

    metrics = _extract_metrics(
        all_results,
        deepeval_results,
        bertscore_results,
        rejection_results,
    )
    return all_results, deepeval_results, bertscore_results, rejection_results, metrics


def main() -> None:
    args = build_parser().parse_args()

    print("=" * 78)
    print("  A/B EVALUATION - SISTEM TANYA JAWAB AL-QUR'AN (RAG)")
    print("=" * 78)
    print(f"  Varian A : {args.label_a} -> {args.api_url_a}")
    print(f"  Varian B : {args.label_b} -> {args.api_url_b}")
    print(f"  Dataset  : {args.dataset}")
    print(f"  MaxCases : {args.max_cases if args.max_cases > 0 else 'ALL'}")
    print(f"  DeepEval : {'Dilewati' if args.skip_deepeval else 'Aktif'}")
    print(f"  BERTScore: {'Dilewati' if args.skip_bertscore else 'Aktif'}")
    if not args.skip_deepeval:
        print(
            "  DeepEval Cases: "
            f"{args.max_positive_deepeval if args.max_positive_deepeval > 0 else 'ALL'}"
        )
    print(f"  Query Delay (s): {args.query_delay_seconds}")
    print(f"  DeepEval Delay (s): {args.deepeval_delay_seconds}")
    print(f"  Top-K   : {args.top_k}")
    print("=" * 78)

    dataset = load_dataset(args.dataset)
    if args.max_cases > 0:
        dataset = dataset[:args.max_cases]
        print(f"  Dataset dipotong: {len(dataset)} kasus")

    output_dir = Path(args.output_dir)

    _, _, _, _, metrics_a = evaluate_variant(
        args.label_a,
        args.api_url_a,
        dataset,
        args.auth_token_a,
        args.skip_deepeval,
        args.skip_bertscore,
        args.eval_model,
        args.eval_model_fallbacks,
        output_dir,
        args.query_delay_seconds,
        args.max_positive_deepeval,
        args.deepeval_delay_seconds,
        args.top_k,
    )

    _, _, _, _, metrics_b = evaluate_variant(
        args.label_b,
        args.api_url_b,
        dataset,
        args.auth_token_b,
        args.skip_deepeval,
        args.skip_bertscore,
        args.eval_model,
        args.eval_model_fallbacks,
        output_dir,
        args.query_delay_seconds,
        args.max_positive_deepeval,
        args.deepeval_delay_seconds,
        args.top_k,
    )

    _print_comparison(args.label_a, args.label_b, metrics_a, metrics_b)
    ab_summary = _export_ab_summary(
        output_dir,
        args.label_a,
        args.label_b,
        metrics_a,
        metrics_b,
    )

    print(f"\n  Ringkasan A/B tersimpan: {ab_summary}")
    print("  Selesai.")


if __name__ == "__main__":
    main()
