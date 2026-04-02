import time

import httpx

from .utils import is_rejection


def call_rag_api(
    api_url: str,
    pertanyaan: str,
    auth_token: str | None = None,
    timeout: int = 120,
    top_k: int = 3,
) -> dict:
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

            konteks_list = []
            for ref in referensi:
                konteks_list.append(
                    f"Surah {ref['surah']} Ayat {ref['ayat']}: "
                    f"{ref.get('terjemahan', '')}"
                )

            rejected = is_rejection(jawaban)
            results.append({
                "id": case.get("id", i),
                "kategori": case.get("kategori", ""),
                "topik": case.get("topik", ""),
                "pertanyaan": pertanyaan,
                "should_answer": case.get("should_answer", True),
                "jawaban_referensi": case.get("jawaban_referensi", ""),
                "jawaban_sistem": jawaban,
                "skor_tertinggi": skor,
                "jumlah_referensi": len(referensi),
                "retrieval_context": konteks_list,
                "is_rejection": rejected,
                "waktu_respons": round(elapsed, 2),
                "error": None,
            })
            status_icon = "OK" if not rejected else "TOLAK"
            print(f"{status_icon}  ({elapsed:.1f}s, skor={skor:.4f})")

        except Exception as e:
            elapsed = time.time() - start
            results.append({
                "id": case.get("id", i),
                "kategori": case.get("kategori", ""),
                "topik": case.get("topik", ""),
                "pertanyaan": pertanyaan,
                "should_answer": case.get("should_answer", True),
                "jawaban_referensi": case.get("jawaban_referensi", ""),
                "jawaban_sistem": "",
                "skor_tertinggi": 0.0,
                "jumlah_referensi": 0,
                "retrieval_context": [],
                "is_rejection": True,
                "waktu_respons": round(elapsed, 2),
                "error": str(e),
            })
            print(f"ERROR: {e}")

        if request_delay_seconds > 0 and i < total:
            time.sleep(request_delay_seconds)

    return results


def check_backend_health(api_url: str) -> dict:
    health = httpx.get(f"{api_url.rstrip('/')}/health", timeout=10)
    health.raise_for_status()
    return health.json()


def split_results(all_results: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    positive = [r for r in all_results if r["should_answer"] and not r.get("error")]
    negative = [r for r in all_results if not r["should_answer"] and not r.get("error")]
    errors = [r for r in all_results if r.get("error")]
    return positive, negative, errors
