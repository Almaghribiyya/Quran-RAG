# WHY: Semua format output evaluasi dipusatkan di file ini agar jalur laporan
# terminal dan CSV konsisten untuk kebutuhan sidang/audit.
# WARNING: Nama kolom CSV dianggap kontrak artefak; perubahan butuh sinkronisasi docs.
# Ref: docs/reports/ringkasan_sidang_terkonsolidasi.md

# =======
# Imports
# =======

import csv
from datetime import datetime
from pathlib import Path


# =================
# Console Reporting
# =================


def print_summary(
    deepeval_results: dict,
    bertscore_results: dict,
    rejection_results: dict,
    all_results: list[dict],
) -> None:
    # WHY: Ringkasan terminal dibuat ringkas agar reviewer cepat membaca status run.
    """Tampilkan ringkasan metrik dan distribusi hasil ke terminal."""
    try:
        from tabulate import tabulate
    except ImportError:
        print("[!] tabulate belum terinstall: pip install tabulate")
        return

    print()
    print("=" * 70)
    print("     RINGKASAN EVALUASI SISTEM TANYA JAWAB AL-QUR'AN (RAG)")
    print("=" * 70)

    summary_data: list[list] = []

    if deepeval_results:
        metric_source = deepeval_results.get("metric_source", "deepeval")
        faithfulness_label = "Faithfulness (DeepEval)"
        relevancy_label = "Answer Relevancy (DeepEval)"
        if metric_source == "local_proxy":
            faithfulness_label = "Faithfulness (Local Proxy)"
            relevancy_label = "Answer Relevancy (Local Proxy)"
        elif metric_source == "local_proxy_fallback":
            faithfulness_label = "Faithfulness (Local Proxy Fallback)"
            relevancy_label = "Answer Relevancy (Local Proxy Fallback)"

        summary_data.append([
            faithfulness_label,
            f"{deepeval_results['avg_faithfulness']:.4f}",
            f"{deepeval_results['total_evaluated']} kasus",
        ])
        summary_data.append([
            relevancy_label,
            f"{deepeval_results['avg_answer_relevancy']:.4f}",
            f"{deepeval_results['total_evaluated']} kasus",
        ])

        local_proxy = deepeval_results.get("local_relevancy_proxy")
        if (
            metric_source not in {"local_proxy", "local_proxy_fallback"}
            and local_proxy
            and local_proxy.get("details")
        ):
            summary_data.append([
                "Answer Relevancy (Local Proxy)",
                f"{local_proxy.get('avg_score', 0):.4f}",
                f"{len(local_proxy.get('details', []))} kasus",
            ])

        local_faithfulness = deepeval_results.get("local_faithfulness_proxy")
        if (
            metric_source not in {"local_proxy", "local_proxy_fallback"}
            and local_faithfulness
            and local_faithfulness.get("details")
        ):
            summary_data.append([
                "Faithfulness (Local Proxy)",
                f"{local_faithfulness.get('avg_score', 0):.4f}",
                f"{len(local_faithfulness.get('details', []))} kasus",
            ])

    if bertscore_results:
        summary_data.append([
            "BERTScore Precision",
            f"{bertscore_results['avg_precision']:.4f}",
            f"{bertscore_results['total_evaluated']} kasus",
        ])
        summary_data.append([
            "BERTScore Recall",
            f"{bertscore_results['avg_recall']:.4f}",
            f"{bertscore_results['total_evaluated']} kasus",
        ])
        summary_data.append([
            "BERTScore F1",
            f"{bertscore_results['avg_f1']:.4f}",
            f"{bertscore_results['total_evaluated']} kasus",
        ])

    if rejection_results and rejection_results.get("total", 0) > 0:
        pct = rejection_results["accuracy"] * 100
        summary_data.append([
            "Negative Rejection Rate",
            f"{pct:.1f}%",
            f"{rejection_results['correct']}/{rejection_results['total']} kasus",
        ])

    valid_times = [r["waktu_respons"] for r in all_results if not r.get("error")]
    if valid_times:
        avg_time = sum(valid_times) / len(valid_times)
        summary_data.append([
            "Rata-rata Waktu Respons",
            f"{avg_time:.2f} detik",
            f"{len(valid_times)} kasus",
        ])

    if summary_data:
        print()
        print(tabulate(
            summary_data,
            headers=["Metrik", "Nilai", "Sampel"],
            tablefmt="grid",
            colalign=("left", "center", "center"),
        ))

    categories: dict[str, dict] = {}
    for r in all_results:
        cat = r.get("kategori", "lainnya")
        if cat not in categories:
            categories[cat] = {
                "total": 0, "dijawab": 0, "ditolak": 0, "error": 0,
            }
        categories[cat]["total"] += 1
        if r.get("error"):
            categories[cat]["error"] += 1
        elif r["is_rejection"]:
            categories[cat]["ditolak"] += 1
        else:
            categories[cat]["dijawab"] += 1

    cat_data = []
    for cat, s in sorted(categories.items()):
        cat_data.append([cat.capitalize(), s["total"], s["dijawab"], s["ditolak"], s["error"]])

    print("\nDistribusi Hasil per Kategori:")
    print(tabulate(
        cat_data,
        headers=["Kategori", "Total", "Dijawab", "Ditolak", "Error"],
        tablefmt="grid",
        colalign=("left", "center", "center", "center", "center"),
    ))

    print()
    print("=" * 70)


def export_results(
    all_results: list[dict],
    deepeval_results: dict,
    bertscore_results: dict,
    rejection_results: dict,
    output_dir: Path,
) -> None:
    # WHY: Ekspor multi-file memisahkan detail dan ringkasan supaya mudah dilampirkan.
    """Ekspor hasil evaluasi lengkap dan ringkasan metrik ke CSV bertimestamp."""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    path_all = output_dir / f"hasil_evaluasi_{timestamp}.csv"
    with open(path_all, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "ID", "Kategori", "Topik", "Pertanyaan",
            "Harus Dijawab", "Ditolak Sistem", "Benar",
            "Skor Tertinggi", "Jumlah Referensi",
            "Waktu (detik)", "Error",
        ])
        for r in all_results:
            should = r["should_answer"]
            rejected = r["is_rejection"]
            correct = (should and not rejected) or (not should and rejected)
            writer.writerow([
                r["id"], r["kategori"], r["topik"], r["pertanyaan"],
                "Ya" if should else "Tidak",
                "Ya" if rejected else "Tidak",
                "Ya" if correct else "Tidak",
                r["skor_tertinggi"], r["jumlah_referensi"],
                r["waktu_respons"], r.get("error", ""),
            ])
    print(f"\n  Hasil keseluruhan  : {path_all}")

    if deepeval_results and deepeval_results.get("details"):
        path_de = output_dir / f"deepeval_detail_{timestamp}.csv"
        with open(path_de, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["id", "pertanyaan", "faithfulness", "answer_relevancy"],
            )
            w.writeheader()
            w.writerows(deepeval_results["details"])
        print(f"  Detail DeepEval    : {path_de}")

    if bertscore_results and bertscore_results.get("details"):
        path_bs = output_dir / f"bertscore_detail_{timestamp}.csv"
        with open(path_bs, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["id", "pertanyaan", "precision", "recall", "f1"],
            )
            w.writeheader()
            w.writerows(bertscore_results["details"])
        print(f"  Detail BERTScore   : {path_bs}")

    path_sum = output_dir / f"ringkasan_metrik_{timestamp}.csv"
    with open(path_sum, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Metrik", "Nilai"])
        if deepeval_results:
            writer.writerow(["Faithfulness (rata-rata)", deepeval_results.get("avg_faithfulness", "")])
            writer.writerow(["Answer Relevancy (rata-rata)", deepeval_results.get("avg_answer_relevancy", "")])
            local_proxy = deepeval_results.get("local_relevancy_proxy")
            if local_proxy and local_proxy.get("details"):
                writer.writerow([
                    "Answer Relevancy Local Proxy (rata-rata)",
                    local_proxy.get("avg_score", ""),
                ])
        if bertscore_results:
            writer.writerow(["BERTScore Precision (rata-rata)", bertscore_results.get("avg_precision", "")])
            writer.writerow(["BERTScore Recall (rata-rata)", bertscore_results.get("avg_recall", "")])
            writer.writerow(["BERTScore F1 (rata-rata)", bertscore_results.get("avg_f1", "")])
        if rejection_results and rejection_results.get("total", 0) > 0:
            writer.writerow(["Negative Rejection Rate", rejection_results.get("accuracy", "")])
            writer.writerow(["Jumlah Kasus Penolakan", rejection_results.get("total", "")])
            writer.writerow(["Penolakan Benar", rejection_results.get("correct", "")])
    print(f"  Ringkasan metrik   : {path_sum}")
