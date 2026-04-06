# WHY: Modul ini menampung seluruh perhitungan metrik agar pipeline utama tetap
# fokus pada orkestrasi, bukan detail scoring.
# WARNING: Perubahan rumus/threshold dapat mengubah interpretasi hasil penelitian.
# Ref: apps/evaluation/eval_core/pipeline.py

# =======
# Imports
# =======

import time
from typing import Any


# ======================
# Local Proxy Evaluators
# ======================


def run_local_relevancy_proxy(
    positive_results: list[dict],
    model_name: str = "intfloat/multilingual-e5-base",
) -> dict:
    # WHY: Proxy lokal dipakai saat evaluator eksternal terhambat quota/rate-limit.
    """Hitung proxy relevansi lokal berbasis cosine query-answer.

    Dipakai saat DeepEval tidak stabil (quota/schema), agar iterasi dev tetap
    punya sinyal relevansi yang konsisten dan hemat token eksternal.
    """
    try:
        from sentence_transformers import SentenceTransformer
        import numpy as np
    except Exception as e:
        return {
            "avg_score": 0.0,
            "details": [],
            "error": f"dependency_error: {e}",
        }

    if not positive_results:
        return {"avg_score": 0.0, "details": []}

    model = SentenceTransformer(model_name)
    scores: list[float] = []
    details: list[dict] = []

    for r in positive_results:
        query_text = f"query: {r['pertanyaan']}"
        answer_text = f"passage: {r['jawaban_sistem']}"
        q_vec = model.encode([query_text], normalize_embeddings=True)[0]
        a_vec = model.encode([answer_text], normalize_embeddings=True)[0]
        score = float(np.dot(q_vec, a_vec))
        scores.append(score)
        details.append(
            {
                "id": r["id"],
                "pertanyaan": r["pertanyaan"][:60],
                "local_relevancy": round(score, 4),
            }
        )

    avg = sum(scores) / len(scores)
    return {
        "avg_score": round(avg, 4),
        "details": details,
    }


def run_local_faithfulness_proxy(
    positive_results: list[dict],
    model_name: str = "intfloat/multilingual-e5-base",
) -> dict:
    # WHY: Proxy faithfulness menjaga sinyal grounding saat DeepEval tidak reliabel.
    """Hitung proxy faithfulness lokal berbasis cosine answer-context.

    Untuk tiap kasus, skor faithfulness diambil sebagai kemiripan maksimum
    antara jawaban sistem dan daftar retrieval_context yang tersedia.
    """
    try:
        from sentence_transformers import SentenceTransformer
        import numpy as np
    except Exception as e:
        return {
            "avg_score": 0.0,
            "details": [],
            "error": f"dependency_error: {e}",
        }

    if not positive_results:
        return {"avg_score": 0.0, "details": []}

    model = SentenceTransformer(model_name)
    scores: list[float] = []
    details: list[dict] = []

    for r in positive_results:
        answer_text = (r.get("jawaban_sistem") or "").strip()
        contexts = r.get("retrieval_context") or []

        if not answer_text or not contexts:
            score = 0.0
        else:
            a_vec = model.encode([f"passage: {answer_text}"], normalize_embeddings=True)[0]
            context_texts = [f"passage: {ctx}" for ctx in contexts if str(ctx).strip()]
            if not context_texts:
                score = 0.0
            else:
                ctx_vecs = model.encode(context_texts, normalize_embeddings=True)
                sims = [float(np.dot(a_vec, c_vec)) for c_vec in ctx_vecs]
                score = max(sims) if sims else 0.0

        scores.append(score)
        details.append(
            {
                "id": r["id"],
                "pertanyaan": r["pertanyaan"][:60],
                "local_faithfulness": round(score, 4),
            }
        )

    avg = sum(scores) / len(scores)
    return {
        "avg_score": round(avg, 4),
        "details": details,
    }


def run_deepeval_evaluation(
    positive_results: list[dict],
    model: Any,
    model_label: str,
    sleep_seconds: float = 0.0,
) -> dict:
    # WHY: DeepEval utama dipisah agar fallback model mudah dipanggil berulang.
    """Jalankan DeepEval untuk kasus positif dan kumpulkan skor detail."""
    try:
        from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric
        from deepeval.test_case import LLMTestCase
    except Exception:
        print("\n[!] deepeval belum terinstall. Jalankan:")
        print("    pip install deepeval")
        return {}

    n = len(positive_results)
    print(f"\n--- DeepEval ({n} kasus, model: {model_label}) ---")

    try:
        faithfulness_metric = FaithfulnessMetric(
            threshold=0.7,
            model=model,
            verbose_mode=False,
        )
        relevancy_metric = AnswerRelevancyMetric(
            threshold=0.7,
            model=model,
            verbose_mode=False,
        )
    except BaseException as e:
        print(f"[!] Inisialisasi DeepEval gagal: {e}")
        return {
            "avg_faithfulness": 0,
            "avg_answer_relevancy": 0,
            "total_evaluated": n,
            "faithfulness_scores": [],
            "relevancy_scores": [],
            "details": [],
        }

    faithfulness_scores: list[float] = []
    relevancy_scores: list[float] = []
    detail_rows: list[dict] = []

    for i, r in enumerate(positive_results, 1):
        label = r["pertanyaan"][:50]
        print(f"  [{i:>2}/{n}] {label}...", end="  ", flush=True)

        test_case = LLMTestCase(
            input=r["pertanyaan"],
            actual_output=r["jawaban_sistem"],
            retrieval_context=(
                r["retrieval_context"]
                if r["retrieval_context"]
                else ["Tidak ada konteks"]
            ),
            expected_output=r["jawaban_referensi"],
        )

        f_score = None
        r_score = None

        try:
            faithfulness_metric.measure(test_case)
            f_score = faithfulness_metric.score
            faithfulness_scores.append(f_score)
        except BaseException as e:
            print(f"[Faith err: {e}] ", end="")

        try:
            relevancy_metric.measure(test_case)
            r_score = relevancy_metric.score
            relevancy_scores.append(r_score)
        except BaseException as e:
            print(f"[Relv err: {e}] ", end="")

        detail_rows.append({
            "id": r["id"],
            "pertanyaan": r["pertanyaan"][:60],
            "faithfulness": round(f_score, 4) if f_score is not None else "N/A",
            "answer_relevancy": round(r_score, 4) if r_score is not None else "N/A",
        })
        print("OK")

        if sleep_seconds > 0 and i < n:
            time.sleep(sleep_seconds)

    avg_f = (
        sum(faithfulness_scores) / len(faithfulness_scores)
        if faithfulness_scores
        else 0
    )
    avg_r = (
        sum(relevancy_scores) / len(relevancy_scores)
        if relevancy_scores
        else 0
    )

    return {
        "avg_faithfulness": round(avg_f, 4),
        "avg_answer_relevancy": round(avg_r, 4),
        "total_evaluated": n,
        "faithfulness_scores": faithfulness_scores,
        "relevancy_scores": relevancy_scores,
        "details": detail_rows,
    }


def run_bertscore_evaluation(positive_results: list[dict]) -> dict:
    # WHY: BERTScore jadi metrik semantik pelengkap yang independen dari judge LLM.
    """Hitung BERTScore (precision, recall, f1) untuk kasus positif."""
    try:
        from bert_score import score as bert_score_fn
    except ImportError:
        print("\n[!] bert-score belum terinstall. Jalankan:")
        print("    pip install bert-score")
        return {}

    valid = [r for r in positive_results if r.get("jawaban_referensi", "").strip()]
    if not valid:
        print("\n[!] Tidak ada kasus dengan jawaban referensi untuk BERTScore.")
        return {}

    n = len(valid)
    print(f"\n--- BERTScore ({n} kasus) ---")

    candidates = [r["jawaban_sistem"] for r in valid]
    references = [r["jawaban_referensi"] for r in valid]

    P, R, F1 = bert_score_fn(
        candidates,
        references,
        lang="id",
        verbose=True,
        rescale_with_baseline=True,
    )

    detail_rows: list[dict] = []
    for i, r in enumerate(valid):
        detail_rows.append({
            "id": r["id"],
            "pertanyaan": r["pertanyaan"][:60],
            "precision": round(P[i].item(), 4),
            "recall": round(R[i].item(), 4),
            "f1": round(F1[i].item(), 4),
        })

    return {
        "avg_precision": round(P.mean().item(), 4),
        "avg_recall": round(R.mean().item(), 4),
        "avg_f1": round(F1.mean().item(), 4),
        "total_evaluated": n,
        "details": detail_rows,
    }


def evaluate_negative_rejection(negative_results: list[dict]) -> dict:
    # WHY: Domain gate penting; kasus negatif harus ditolak konsisten.
    """Evaluasi akurasi penolakan untuk kasus yang seharusnya ditolak."""
    if not negative_results:
        return {"accuracy": None, "total": 0, "correct": 0, "details": []}

    n = len(negative_results)
    print(f"\n--- Negative Rejection ({n} kasus) ---")

    correct = 0
    detail_rows: list[dict] = []

    for r in negative_results:
        rejected = r["is_rejection"]
        if rejected:
            correct += 1

        detail_rows.append({
            "id": r["id"],
            "pertanyaan": r["pertanyaan"][:60],
            "ditolak": "Ya" if rejected else "Tidak",
            "skor": r["skor_tertinggi"],
            "benar": rejected,
        })

        icon = "OK" if rejected else "GAGAL"
        print(f"  {icon}  {r['pertanyaan'][:55]}  (skor={r['skor_tertinggi']:.4f})")

    accuracy = correct / n if n else 0
    return {
        "accuracy": round(accuracy, 4),
        "total": n,
        "correct": correct,
        "details": detail_rows,
    }
