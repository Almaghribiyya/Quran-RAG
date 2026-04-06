"""API client untuk evaluasi RAG.

Aturan komentar file ini:
- Fokus pada ALASAN desain, bukan mengulang sintaks Python.
- Jangan ubah kontrak field hasil evaluasi tanpa sinkronisasi `reporting.py`.
- Hindari perubahan perilaku; refactor hanya untuk keterbacaan.
"""

import time

import httpx

from .utils import is_rejection


def _build_context_list(referensi: list[dict]) -> list[str]:
    """Bangun retrieval context ringkas dari daftar referensi ayat."""
    return [
        f"Surah {ref['surah']} Ayat {ref['ayat']}: {ref.get('terjemahan', '')}"
        for ref in referensi
    ]


def _build_result_row(
    case: dict,
    case_id: int,
    pertanyaan: str,
    should_answer: bool,
    jawaban_referensi: str,
    jawaban: str,
    skor: float,
    referensi: list[dict],
    elapsed: float,
    error: str | None,
) -> dict:
    """Bangun row hasil evaluasi dengan skema stabil lintas pipeline."""
    return {
        "id": case.get("id", case_id),
        "kategori": case.get("kategori", ""),
        "topik": case.get("topik", ""),
        "pertanyaan": pertanyaan,
        "should_answer": should_answer,
        "jawaban_referensi": jawaban_referensi,
        "jawaban_sistem": jawaban,
        "skor_tertinggi": skor,
        "jumlah_referensi": len(referensi),
        "retrieval_context": _build_context_list(referensi),
        "is_rejection": is_rejection(jawaban) if not error else True,
        "waktu_respons": round(elapsed, 2),
        "error": error,
    }


def call_rag_api(
    api_url: str,
    pertanyaan: str,
    auth_token: str | None = None,
    timeout: int = 120,
    top_k: int = 3,
) -> dict:
    """Panggil endpoint `/api/ask` dan kembalikan respons JSON mentah."""
    headers = {"Content-Type": "application/json"}
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"

    payload = {
        "pertanyaan": pertanyaan,
        "top_k": top_k,
        "riwayat_percakapan": [],
    }

    response = httpx.post(
        f"{api_url.rstrip('/')}/api/ask",
        json=payload,
        headers=headers,
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()


def query_all(
    dataset: list[dict],
    api_url: str,
    auth_token: str | None = None,
    request_delay_seconds: float = 0.0,
    top_k: int = 3,
    max_cases: int = 0,
) -> list[dict]:
    """Kirim seluruh kasus uji ke backend dan kumpulkan hasil terstruktur."""
    if max_cases > 0:
        dataset = dataset[:max_cases]

    results = []
    total = len(dataset)

    for i, case in enumerate(dataset, 1):
        pertanyaan = case["pertanyaan"]
        label = pertanyaan if len(pertanyaan) <= 55 else pertanyaan[:55] + "..."
        print(f"  [{i:>2}/{total}] {label}", end="  ", flush=True)

        start = time.time()
        try:
            resp = call_rag_api(
                api_url,
                pertanyaan,
                auth_token,
                top_k=top_k,
            )
            elapsed = time.time() - start

            jawaban = resp.get("jawaban_llm", "")
            referensi = resp.get("referensi", [])
            skor = resp.get("skor_tertinggi", 0.0)
            should_answer = case.get("should_answer", True)
            jawaban_referensi = case.get("jawaban_referensi", "")

            results.append(
                _build_result_row(
                    case=case,
                    case_id=i,
                    pertanyaan=pertanyaan,
                    should_answer=should_answer,
                    jawaban_referensi=jawaban_referensi,
                    jawaban=jawaban,
                    skor=skor,
                    referensi=referensi,
                    elapsed=elapsed,
                    error=None,
                )
            )
            rejected = results[-1]["is_rejection"]
            status_icon = "OK" if not rejected else "TOLAK"
            print(f"{status_icon}  ({elapsed:.1f}s, skor={skor:.4f})")

        except Exception as e:
            elapsed = time.time() - start
            results.append(
                _build_result_row(
                    case=case,
                    case_id=i,
                    pertanyaan=pertanyaan,
                    should_answer=case.get("should_answer", True),
                    jawaban_referensi=case.get("jawaban_referensi", ""),
                    jawaban="",
                    skor=0.0,
                    referensi=[],
                    elapsed=elapsed,
                    error=str(e),
                )
            )
            print(f"ERROR: {e}")

        if request_delay_seconds > 0 and i < total:
            time.sleep(request_delay_seconds)

    return results


def check_backend_health(api_url: str) -> dict:
    """Periksa endpoint health backend dan kembalikan JSON status."""
    health = httpx.get(f"{api_url.rstrip('/')}/health", timeout=10)
    health.raise_for_status()
    return health.json()


def split_results(all_results: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """Pisahkan hasil ke grup positif, negatif, dan error."""
    positive = [r for r in all_results if r["should_answer"] and not r.get("error")]
    negative = [r for r in all_results if not r["should_answer"] and not r.get("error")]
    errors = [r for r in all_results if r.get("error")]
    return positive, negative, errors
