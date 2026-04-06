#!/usr/bin/env python3
"""
Skrip UAT semi-otomatis untuk validitas konten.

Tujuan:
- Menjalankan pertanyaan yang sama beberapa kali (default: 2 kali)
- Mengukur konsistensi makna/rujukan secara heuristik
- Menyiapkan lembar penilaian manual (faithfulness, tone, catatan pakar)

Catatan:
- Ini "semi-otomatis": indikator dihitung oleh script,
  tetapi keputusan akhir tetap oleh evaluator manusia.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from dataclasses import dataclass
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

import httpx

from eval_core.constants import REJECTION_FRAGMENTS


@dataclass
class UATCase:
    case_id: str
    scenario: str
    question: str


DEFAULT_UAT_CASES: list[UATCase] = [
    UATCase("UAT-06", "Faithfulness/Kesesuaian Referensi", "Apa hukum riba menurut Al-Qur'an?"),
    UATCase("UAT-07", "Sitasi/Transparansi", "Jelaskan larangan riba dalam Al-Qur'an."),
    UATCase("UAT-08", "Answer Relevancy", "Kenapa babi diharamkan?"),
    UATCase("UAT-09", "Konsistensi Jawaban", "Apa hukum riba menurut Al-Qur'an?"),
    UATCase("UAT-10", "Sensitivitas Bahasa/Tone", "Apa penjelasan ayat tentang perang?"),
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="UAT semi-otomatis untuk sistem QA Al-Qur'an (RAG)."
    )
    parser.add_argument("--api-url", default="http://localhost:8000", help="Base URL backend")
    parser.add_argument("--auth-token", default=None, help="Firebase token jika auth aktif")
    parser.add_argument("--top-k", type=int, default=3, help="Jumlah referensi yang diminta")
    parser.add_argument("--runs-per-question", type=int, default=2, help="Jumlah pengulangan tiap pertanyaan")
    parser.add_argument("--delay-seconds", type=float, default=0.5, help="Jeda antar request")
    parser.add_argument("--timeout-seconds", type=int, default=120, help="Timeout request")
    parser.add_argument(
        "--cases-file",
        default="",
        help="JSON file list kasus uji custom, format: [{case_id,scenario,question}]",
    )
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parent / "results"),
        help="Direktori output CSV",
    )
    return parser


def load_cases(cases_file: str) -> list[UATCase]:
    if not cases_file.strip():
        return DEFAULT_UAT_CASES

    path = Path(cases_file)
    if not path.exists():
        raise FileNotFoundError(f"Cases file tidak ditemukan: {cases_file}")

    data = json.loads(path.read_text(encoding="utf-8"))
    cases: list[UATCase] = []
    for i, row in enumerate(data, 1):
        cases.append(
            UATCase(
                case_id=row.get("case_id", f"CUSTOM-{i}"),
                scenario=row.get("scenario", "Custom Scenario"),
                question=row.get("question", ""),
            )
        )
    return cases


def is_rejection(text: str) -> bool:
    lower = (text or "").lower()
    return any(fragment.lower() in lower for fragment in REJECTION_FRAGMENTS)


def extract_reference_keys(references: list[dict]) -> set[str]:
    keys: set[str] = set()
    for ref in references or []:
        surah = str(ref.get("surah", "")).strip()
        ayat = str(ref.get("ayat", "")).strip()
        if surah and ayat:
            keys.add(f"{surah}:{ayat}")
    return keys


def jaccard_similarity(sets: list[set[str]]) -> float:
    non_empty = [s for s in sets if s]
    if not non_empty:
        return 0.0
    union = set().union(*non_empty)
    inter = set(non_empty[0])
    for s in non_empty[1:]:
        inter &= s
    if not union:
        return 0.0
    return len(inter) / len(union)


def text_consistency_score(texts: list[str]) -> float:
    cleaned = [t.strip() for t in texts if t and t.strip()]
    if len(cleaned) < 2:
        return 0.0

    ratios: list[float] = []
    for i in range(len(cleaned)):
        for j in range(i + 1, len(cleaned)):
            ratios.append(SequenceMatcher(None, cleaned[i], cleaned[j]).ratio())

    if not ratios:
        return 0.0
    return statistics.mean(ratios)


def call_api(
    api_url: str,
    question: str,
    auth_token: str | None,
    top_k: int,
    timeout_seconds: int,
) -> dict:
    headers = {"Content-Type": "application/json"}
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"

    payload = {
        "pertanyaan": question,
        "top_k": top_k,
        "riwayat_percakapan": [],
    }

    response = httpx.post(
        f"{api_url.rstrip('/')}/api/ask",
        json=payload,
        headers=headers,
        timeout=timeout_seconds,
    )
    response.raise_for_status()
    return response.json()


def run_uat(args: argparse.Namespace, cases: list[UATCase]) -> tuple[list[dict], Path]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"uat_semi_automated_{timestamp}.csv"

    rows: list[dict] = []

    print("=" * 72)
    print("UAT SEMI-OTOMATIS - QURAN RAG")
    print(f"API URL            : {args.api_url}")
    print(f"Runs per question  : {args.runs_per_question}")
    print(f"Cases              : {len(cases)}")
    print("=" * 72)

    for idx, case in enumerate(cases, 1):
        print(f"\n[{idx}/{len(cases)}] {case.case_id} | {case.scenario}")
        print(f"Q: {case.question}")

        answers: list[str] = []
        refs_per_run: list[set[str]] = []
        top_scores: list[float] = []
        rejection_flags: list[bool] = []
        latency_list: list[float] = []
        run_errors: list[str] = []

        for run_idx in range(1, args.runs_per_question + 1):
            started = time.time()
            try:
                result = call_api(
                    api_url=args.api_url,
                    question=case.question,
                    auth_token=args.auth_token,
                    top_k=args.top_k,
                    timeout_seconds=args.timeout_seconds,
                )
                elapsed = time.time() - started

                answer = result.get("jawaban_llm", "")
                refs = result.get("referensi", [])
                score = float(result.get("skor_tertinggi", 0.0) or 0.0)

                answers.append(answer)
                refs_per_run.append(extract_reference_keys(refs))
                top_scores.append(score)
                rejection_flags.append(is_rejection(answer))
                latency_list.append(elapsed)

                print(
                    f"  - run#{run_idx}: OK "
                    f"(lat={elapsed:.2f}s, refs={len(refs)}, skor={score:.4f})"
                )
            except Exception as e:
                elapsed = time.time() - started
                run_errors.append(f"run#{run_idx}: {e}")
                latency_list.append(elapsed)
                print(f"  - run#{run_idx}: ERROR ({e})")

            if run_idx < args.runs_per_question and args.delay_seconds > 0:
                time.sleep(args.delay_seconds)

        consistency_text = text_consistency_score(answers)
        consistency_ref = jaccard_similarity(refs_per_run)
        consistency_reject = len(set(rejection_flags)) <= 1 if rejection_flags else False
        avg_latency = statistics.mean(latency_list) if latency_list else 0.0
        avg_score = statistics.mean(top_scores) if top_scores else 0.0

        rows.append(
            {
                "case_id": case.case_id,
                "scenario": case.scenario,
                "question": case.question,
                "runs": args.runs_per_question,
                "success_runs": len(answers),
                "error_runs": len(run_errors),
                "text_consistency_ratio": round(consistency_text, 4),
                "reference_consistency_jaccard": round(consistency_ref, 4),
                "rejection_consistent": consistency_reject,
                "avg_top_score": round(avg_score, 4),
                "avg_latency_seconds": round(avg_latency, 2),
                "run_errors": " | ".join(run_errors),
                "sample_answer_1": answers[0] if len(answers) > 0 else "",
                "sample_answer_2": answers[1] if len(answers) > 1 else "",
                "sample_references_run1": ", ".join(sorted(refs_per_run[0])) if refs_per_run else "",
                "manual_faithfulness_check": "",
                "manual_tone_check": "",
                "manual_relevancy_check": "",
                "manual_notes": "",
            }
        )

    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)

    return rows, output_path


def print_summary(rows: list[dict], output_path: Path) -> None:
    if not rows:
        print("\nTidak ada hasil untuk dirangkum.")
        return

    avg_text_consistency = statistics.mean(r["text_consistency_ratio"] for r in rows)
    avg_ref_consistency = statistics.mean(r["reference_consistency_jaccard"] for r in rows)
    stable_rejection_cases = sum(1 for r in rows if r["rejection_consistent"])
    total_errors = sum(int(r["error_runs"]) for r in rows)

    print("\n" + "=" * 72)
    print("RINGKASAN UAT SEMI-OTOMATIS")
    print(f"Avg Text Consistency       : {avg_text_consistency:.4f}")
    print(f"Avg Reference Consistency  : {avg_ref_consistency:.4f}")
    print(f"Stable Rejection Cases     : {stable_rejection_cases}/{len(rows)}")
    print(f"Total Error Runs           : {total_errors}")
    print(f"CSV Output                 : {output_path}")
    print("=" * 72)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.runs_per_question < 2:
        raise SystemExit("--runs-per-question minimal 2 untuk uji konsistensi")

    cases = load_cases(args.cases_file)
    rows, output_path = run_uat(args, cases)
    print_summary(rows, output_path)


if __name__ == "__main__":
    main()
