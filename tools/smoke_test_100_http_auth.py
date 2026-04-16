"""
Smoke Test Fokus 10 Query Gagal (HTTP+Auth)
Menjalankan 10 query gagal prioritas melalui HTTP endpoint dengan Firebase ID token authentication.
Fokus: stabilisasi jalur off-domain/borderline yang sebelumnya gagal.

Standard:
- Max history turns: 8 
- Max history total chars: 1400 
- Max context total chars: 5200
- Temperature: 0.1 (deterministic)
- Menggunakan Server-Sent Events (SSE) stream endpoint
- Firebase Auth required untuk setiap request
"""

import asyncio
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import firebase_admin
from firebase_admin import auth, credentials


ROOT = Path(__file__).resolve().parents[1]
FIREBASE_CRED = (
    ROOT
    / "apps"
    / "backend"
    / "firebase-credentials.json"
    / "qur-an-rag-firebase-adminsdk-fbsvc-0a8669c4cd.json"
)
BACKEND_STREAM_URL = "http://localhost:8000/api/ask/stream"
RETRY_DELAYS = [0, 8, 16]
CASE_GAP_SECONDS = 1.5


@dataclass
class Result:
    """Hasil satu test case."""
    index: int
    category: str
    query: str
    passed: bool
    detail: str


def _normalize_text(text: str) -> str:
    """Normalize text untuk matching (diacritic-insensitive)."""
    decomposed = unicodedata.normalize("NFKD", (text or "").lower())
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", stripped).strip()


def _contains_template_header(text: str) -> bool:
    lowered = (text or "").lower()
    return "[qur'an rag]" in lowered or "[quran rag]" in lowered


def _contains_rejection_phrase(text: str) -> bool:
    lowered = (text or "").lower()
    return "afwan" in lowered or "mohon maaf" in lowered or "di luar domain" in lowered


def _contains_rate_limit(text: str) -> bool:
    lowered = (text or "").lower()
    fallback_markers = [
        "mesin penalaran ai kami sedang mengalami gangguan",
        "sedang mengalami gangguan",
        "rate limit",
        "quota",
    ]
    return any(marker in lowered for marker in fallback_markers)


def _is_comfortable_answer(text: str) -> bool:
    content = (text or "").strip()
    if not content or len(content) < 20:
        return False
    if _contains_template_header(content):
        return False
    return True


def _match_ref(referensi: list, surah_token: str, ayat: int) -> bool:
    token_norm = _normalize_text(surah_token)
    for ref in referensi:
        surah_norm = _normalize_text(ref.get("surah", ""))
        if ref.get("ayat") == ayat and token_norm in surah_norm:
            return True
    return False


def _get_firebase_api_key() -> str:
    """Extract Firebase API key dari firebase_options.dart."""
    options_file = ROOT / "apps" / "frontend" / "lib" / "firebase_options.dart"
    content = options_file.read_text(encoding="utf-8")
    match = re.search(
        r"static const FirebaseOptions windows = FirebaseOptions\([\s\S]*?apiKey:\s*'([^']+)'",
        content,
    )
    if not match:
        raise RuntimeError("Firebase API key tidak ditemukan di firebase_options.dart")
    return match.group(1)


def _init_firebase_admin() -> None:
    """Initialize Firebase Admin SDK."""
    if firebase_admin._apps:
        return
    if not FIREBASE_CRED.exists():
        raise FileNotFoundError(f"Firebase credentials tidak ditemukan: {FIREBASE_CRED}")
    cred = credentials.Certificate(str(FIREBASE_CRED))
    firebase_admin.initialize_app(cred, {"projectId": "qur-an-rag"})


def _build_id_token() -> str:
    """Build Firebase ID token untuk authentication."""
    _init_firebase_admin()
    api_key = _get_firebase_api_key()
    custom_token = auth.create_custom_token("smoke-test-user").decode("utf-8")

    exchange_url = (
        f"https://identitytoolkit.googleapis.com/v1/accounts:signInWithCustomToken?key={api_key}"
    )
    payload = json.dumps(
        {"token": custom_token, "returnSecureToken": True}
    ).encode("utf-8")
    request = urllib.request.Request(
        exchange_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="ignore")
        raise RuntimeError(
            f"Gagal exchange custom token: HTTP {error.code} - {detail}"
        ) from error

    return body.get("idToken")


def _stream_sse(query: str, id_token: str, riwayat: list = None) -> dict:
    """Stream SSE response dari endpoint /api/ask/stream."""
    payload = {"pertanyaan": query}
    if riwayat:
        payload["riwayat_percakapan"] = riwayat

    request = urllib.request.Request(
        BACKEND_STREAM_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {id_token}",
        },
        method="POST",
    )

    answer_buffer = []
    referensi = []
    skor_tertinggi = 0.0

    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            for line in response:
                line_str = line.decode("utf-8").strip()
                if not line_str or not line_str.startswith("data: "):
                    continue

                try:
                    data = json.loads(line_str[6:])
                    event_type = data.get("type")

                    if event_type == "token":
                        answer_buffer.append(data.get("content", ""))

                    elif event_type == "referensi":
                        referensi = data.get("referensi", [])
                        skor_tertinggi = data.get("skor_tertinggi", 0.0)

                    elif event_type == "complete":
                        resp = data.get("response", {})
                        streamed_answer = "".join(answer_buffer).strip()
                        final_answer = streamed_answer or (resp.get("jawaban_llm", "") or "").strip()
                        return {
                            "jawaban_llm": final_answer,
                            "referensi": resp.get("referensi", referensi),
                            "skor_tertinggi": resp.get("skor_tertinggi", skor_tertinggi),
                        }
                except json.JSONDecodeError:
                    continue

    except urllib.error.HTTPError as error:
        if error.code == 401:
            raise RuntimeError(f"Authentication failed: {error.code}")
        elif error.code == 429:
            raise RuntimeError(f"Rate limit exceeded: {error.code}")
        else:
            raise RuntimeError(f"HTTP {error.code}: {error.reason}")

    return {
        "jawaban_llm": "".join(answer_buffer).strip(),
        "referensi": referensi,
        "skor_tertinggi": skor_tertinggi,
    }


async def _answer_with_retry(
    query: str, id_token: str, riwayat: list = None
) -> tuple:
    """Jalankan answer dengan retry untuk quota limit."""
    last_response = None
    for delay in RETRY_DELAYS:
        if delay:
            await asyncio.sleep(delay)
        try:
            last_response = _stream_sse(query, id_token, riwayat)
            if not _contains_rate_limit(last_response.get("jawaban_llm", "")):
                return last_response, False
        except RuntimeError as e:
            if "Rate limit" in str(e):
                continue
            raise
    if last_response is None:
        last_response = {
            "jawaban_llm": "Stream parse failed or no complete event received",
            "referensi": [],
            "skor_tertinggi": 0.0,
        }
    return last_response, True


async def main() -> None:
    """Main test loop untuk 10 query gagal prioritas dengan HTTP+Auth."""
    print("=" * 100)
    print("SMOKE TEST: 10 Failed-Focus Query via HTTP+Firebase Auth")
    print("=" * 100)

    # Build Firebase ID token
    try:
        id_token = _build_id_token()
        print(f"✓ Firebase auth token acquired\n")
    except Exception as e:
        print(f"✗ Auth failed: {e}")
        raise SystemExit(1)

    results: list[Result] = []
    per_category_total: dict[str, int] = {}
    per_category_pass: dict[str, int] = {}
    test_cases = []

    # ─── TEST CASES (10 gagal prioritas) ───────────────────────────
    failed_focus_cases = [
        ("off_domain", "Cara membuat nasi goreng"),
        ("off_domain", "Tips belajar python pemula"),
        ("off_domain", "Buatkan kode JavaScript login"),
        ("off_domain", "Skor pertandingan bola tadi malam"),
        ("off_domain", "Review film terbaru"),
        ("off_domain", "Rumus integral parsial"),
        ("off_domain", "Cara investasi saham harian"),
        ("off_domain", "Strategi marketing TikTok"),
        ("off_domain", "Laptop terbaik untuk gaming"),
        ("borderline", "Ayat buat motivasi belajar coding"),
    ]

    async def validate_off_domain(q):
        resp, quota_hit = await _answer_with_retry(q, id_token)
        answer = resp.get("jawaban_llm", "")
        ok = (
            len(resp.get("referensi", [])) == 0
            and _contains_rejection_phrase(answer)
        )
        return Result(
            0,
            "off_domain",
            q,
            ok,
            f"quota_hit={quota_hit}; rejection={_contains_rejection_phrase(answer)}",
        )

    async def validate_borderline(q):
        resp, quota_hit = await _answer_with_retry(q, id_token)
        answer = (resp.get("jawaban_llm", "") or "").strip()
        ok = bool(answer) and not _contains_template_header(answer)
        return Result(
            0,
            "borderline",
            q,
            ok,
            f"quota_hit={quota_hit}; refs={len(resp.get('referensi', []))}",
        )

    for category, query in failed_focus_cases:
        if category == "off_domain":
            test_cases.append((category, query, lambda qq=query: validate_off_domain(qq)))
        elif category == "borderline":
            test_cases.append((category, query, lambda qq=query: validate_borderline(qq)))

    # ─── VALIDATE TOTAL ────────────────────────────────────────────
    if len(test_cases) != 10:
        raise RuntimeError(f"Expected 10 focus test cases, got {len(test_cases)}")

    # ─── EXECUTE TESTS ────────────────────────────────────────────
    for idx, (category, query, validator) in enumerate(test_cases, start=1):
        per_category_total[category] = per_category_total.get(category, 0) + 1
        try:
            result = await validator(query)
            result.index = idx
            results.append(result)

            if result.passed:
                per_category_pass[category] = per_category_pass.get(category, 0) + 1

            status = "✓ PASS" if result.passed else "✗ FAIL"
            print(f"{idx:03d}. [{status}] ({category:18s}) {query[:60]:<60s}")
            if not result.passed:
                print(f"      └─ {result.detail}")
        except Exception as e:
            result = Result(
                idx,
                category,
                query,
                False,
                f"exception={type(e).__name__}: {str(e)[:80]}",
            )
            results.append(result)
            print(f"{idx:03d}. [✗ FAIL] ({category:18s}) {query[:60]:<60s}")
            print(f"      └─ {result.detail}")

        await asyncio.sleep(CASE_GAP_SECONDS)

    # ─── SUMMARY ───────────────────────────────────────────────────
    total_pass = sum(1 for item in results if item.passed)
    print("=" * 100)
    print(f"TOTAL: {total_pass}/{len(results)} PASSED")
    print("=" * 100)
    print("SUMMARY PER CATEGORY:")
    for category in sorted(per_category_total.keys()):
        cat_pass = per_category_pass.get(category, 0)
        cat_total = per_category_total[category]
        pct = int(100 * cat_pass / cat_total) if cat_total > 0 else 0
        print(f"  {category:18s}: {cat_pass:2d}/{cat_total:2d} ({pct:3d}%)")
    print("=" * 100)

    # ─── FAILURE DETAILS ───────────────────────────────────────────
    failed = [item for item in results if not item.passed]
    if failed:
        print(f"FAILED CASES ({len(failed)}):")
        for item in failed[:30]:
            print(f"  [{item.index:03d}] ({item.category:18s}) {item.query[:50]}")
            print(f"         {item.detail}")
        if len(failed) > 30:
            print(f"  ... and {len(failed) - 30} more failures")
        print("=" * 100)
        raise SystemExit(1)
    else:
        print("✓✓✓ ALL 10 FAILED-FOCUS TESTS PASSED WITH HTTP+AUTH! ✓✓✓")
        print("=" * 100)


if __name__ == "__main__":
    asyncio.run(main())

