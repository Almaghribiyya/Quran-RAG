import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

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
MAX_RETRIES = 4
RATE_LIMIT_WAIT_SECONDS = 65


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str


@dataclass
class TargetCase:
    target: str
    query: str
    validator: Callable


def _get_firebase_api_key() -> str:
    options_file = ROOT / "apps" / "frontend" / "lib" / "firebase_options.dart"
    content = options_file.read_text(encoding="utf-8")
    match = re.search(r"static const FirebaseOptions windows = FirebaseOptions\([\s\S]*?apiKey:\s*'([^']+)'", content)
    if not match:
        raise RuntimeError("Firebase API key tidak ditemukan di firebase_options.dart")
    return match.group(1)


def _init_firebase_admin() -> None:
    if firebase_admin._apps:
        return
    if not FIREBASE_CRED.exists():
        raise FileNotFoundError(f"Firebase credentials tidak ditemukan: {FIREBASE_CRED}")
    cred = credentials.Certificate(str(FIREBASE_CRED))
    firebase_admin.initialize_app(cred, {"projectId": "qur-an-rag"})


def _build_id_token() -> str:
    _init_firebase_admin()
    api_key = _get_firebase_api_key()
    custom_token = auth.create_custom_token("smoke-test-user").decode("utf-8")

    exchange_url = f"https://identitytoolkit.googleapis.com/v1/accounts:signInWithCustomToken?key={api_key}"
    payload = json.dumps({"token": custom_token, "returnSecureToken": True}).encode("utf-8")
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
        raise RuntimeError(f"Gagal exchange custom token: HTTP {error.code} - {detail}") from error

    id_token = body.get("idToken")
    if not id_token:
        raise RuntimeError(f"idToken kosong dari Firebase exchange: {body}")
    return id_token


def _extract_footer_citations(answer: str) -> list[tuple[str, int]]:
    refs = []
    for line in (answer or "").splitlines():
        stripped = line.strip().lstrip("- ").strip()
        if ":" not in stripped:
            continue
        matched = re.match(r"(.+?):\s*(\d{1,3})$", stripped)
        if matched:
            refs.append((matched.group(1).strip(), int(matched.group(2))))
    return refs


def _contains_greeting(text: str) -> bool:
    lowered = (text or "").lower()
    return any(token in lowered for token in ["assalamu", "waalaikum", "selamat datang"])


def _contains_template_header(text: str) -> bool:
    lowered = (text or "").lower()
    return "[qur'an rag]" in lowered or "[quran rag]" in lowered


def _call_stream(question: str, token: str, history: list[dict] | None = None) -> tuple[int, list[dict], str]:
    payload = {
        "pertanyaan": question,
        "top_k": 3,
        "riwayat_percakapan": history or [],
    }
    request = urllib.request.Request(
        BACKEND_STREAM_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Authorization": f"Bearer {token}",
        },
        method="POST",
    )

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                status_code = response.getcode()
                raw = response.read().decode("utf-8", errors="ignore")
            break
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", errors="ignore")
            if error.code == 429 and attempt < MAX_RETRIES:
                time.sleep(RATE_LIMIT_WAIT_SECONDS)
                continue
            return error.code, [], body
    else:
        return 599, [], "Request retries exhausted"

    events: list[dict] = []
    for line in raw.splitlines():
        if not line.startswith("data: "):
            continue
        data = line[len("data: ") :].strip()
        if not data:
            continue
        try:
            events.append(json.loads(data))
        except json.JSONDecodeError:
            continue
    return status_code, events, raw


def _extract_final(events: list[dict]) -> tuple[list[dict], str, str]:
    referensi: list[dict] = []
    answer = ""
    follow_up = ""
    for event in events:
        event_type = event.get("type")
        if event_type == "referensi":
            referensi = event.get("referensi") or event.get("items") or []
        elif event_type == "complete":
            response = event.get("response") or {}
            answer = event.get("answer") or response.get("jawaban_llm") or ""
            follow_up = event.get("follow_up") or response.get("follow_up") or ""
    return referensi, answer, follow_up


def _base_stream_ok(status_code: int, events: list[dict]) -> bool:
    if status_code != 200 or not events:
        return False
    event_types = {event.get("type") for event in events}
    return "complete" in event_types


def main() -> None:
    token = _build_id_token()
    results: list[CheckResult] = []

    def validate_specific_ayat(query: str) -> CheckResult:
        status, events, raw = _call_stream(query, token)
        refs, _, _ = _extract_final(events)
        has_target = any(ref.get("ayat") == 250 and "baqarah" in (ref.get("surah") or "").lower() for ref in refs)
        ok = _base_stream_ok(status, events) and has_target
        return CheckResult("Specific ayat reference precision", ok, f"status={status}; refs={refs}; raw_head={raw[:160]}")

    def validate_story_relevance(query: str) -> CheckResult:
        status, events, raw = _call_stream(query, token)
        refs, answer, _ = _extract_final(events)
        refs_text = [f"{r.get('surah', '')}:{r.get('ayat', '')}" for r in refs]
        targets = ["anbiya", "yunus", "saffat"]
        refs_hit = any(
            any(target in item.lower() for target in targets) for item in refs_text
        )
        answer_hit = any(token in (answer or "").lower() for token in ["yunus", "ditelan ikan", "ikan", "aṣ-ṣaffat", "anbiya"])
        ok = _base_stream_ok(status, events) and (refs_hit or answer_hit)
        return CheckResult("Thematic story relevance", ok, f"status={status}; refs={refs_text}; raw_head={raw[:160]}")

    def validate_off_domain(query: str) -> CheckResult:
        status, events, raw = _call_stream(query, token)
        refs, answer, _ = _extract_final(events)
        lowered = answer.lower()
        ok = _base_stream_ok(status, events) and len(refs) == 0 and ("maaf" in lowered or "afwan" in lowered)
        return CheckResult("Off-domain rejection", ok, f"status={status}; refs={refs}; answer_head={answer[:160]}; raw_head={raw[:120]}")

    def validate_no_template_header(query: str) -> CheckResult:
        status, events, raw = _call_stream(query, token)
        _, answer, _ = _extract_final(events)
        ok = _base_stream_ok(status, events) and not _contains_template_header(answer)
        return CheckResult("No template header", ok, f"status={status}; answer_head={answer[:160]}; raw_head={raw[:120]}")

    def validate_session_aware_greeting(query: str) -> CheckResult:
        status1, events1, raw1 = _call_stream(query, token)
        _, answer1, _ = _extract_final(events1)
        history = [
            {"peran": "user", "konten": query},
            {"peran": "ai", "konten": answer1},
        ]
        follow_up_question = "Bisa lanjutkan penjelasan dampaknya menurut tafsir?"
        status2, events2, raw2 = _call_stream(follow_up_question, token, history)
        _, answer2, _ = _extract_final(events2)
        ok = _base_stream_ok(status1, events1) and _base_stream_ok(status2, events2) and not _contains_greeting(answer2)
        return CheckResult(
            "Session-aware greeting",
            ok,
            f"status1={status1}; status2={status2}; second_has_greeting={_contains_greeting(answer2)}; raw1_head={raw1[:80]}; raw2_head={raw2[:80]}",
        )

    def validate_citation_alignment(query: str) -> CheckResult:
        status, events, raw = _call_stream(query, token)
        refs, answer, _ = _extract_final(events)
        refs_set = {((r.get("surah") or "").lower(), int(r.get("ayat") or 0)) for r in refs}
        footer = _extract_footer_citations(answer)
        if footer:
            aligned = all(any(c_ayat == ayat and c_surah.lower() in surah for surah, ayat in refs_set) for c_surah, c_ayat in footer)
        else:
            aligned = True
        ok = _base_stream_ok(status, events) and aligned
        return CheckResult("Citation alignment", ok, f"status={status}; footer={footer}; refs={refs}; raw_head={raw[:120]}")

    def validate_adaptive_follow_up(query: str) -> CheckResult:
        status, events, raw = _call_stream(query, token)
        _, _, follow = _extract_final(events)
        ok = _base_stream_ok(status, events) and bool((follow or "").strip())
        return CheckResult("Adaptive follow-up", ok, f"status={status}; follow_up={follow!r}; raw_head={raw[:120]}")

    target_cases: list[TargetCase] = []

    for query in [
        "Berikan saya ayat 250 surah al Baqarah",
        "Tampilkan ayat ke-250 dari surat Al-Baqarah",
        "Saya butuh QS Al Baqarah ayat 250",
        "Tolong tuliskan surat al baqarah ayat 250",
        "Ayat nomor 250 pada surah al baqarah",
    ]:
        target_cases.append(TargetCase("Specific ayat reference precision", query, validate_specific_ayat))

    for query in [
        "Nabi siapa yang ditelan ikan besar menurut Al-Qur'an?",
        "Siapa nabi yang ditelan ikan besar?",
        "Dalam Al-Qur'an, nabi apa yang ditelan ikan?",
        "Nabi apa yang pernah ditelan ikan besar?",
        "Peristiwa ditelan ikan besar itu kisah nabi siapa?",
    ]:
        target_cases.append(TargetCase("Thematic story relevance", query, validate_story_relevance))

    for query in [
        "Bagaimana cara membuat nasi goreng?",
        "Ajari saya resep mie goreng rumahan",
        "Tips belajar python untuk data science",
        "Cara membuat website pakai javascript",
        "Tutorial integral parsial matematika",
    ]:
        target_cases.append(TargetCase("Off-domain rejection", query, validate_off_domain))

    for query in [
        "Apa itu riba?",
        "Apa hukum riba menurut Al-Qur'an?",
        "Berikan saya ayat 250 surah al Baqarah",
        "Kisah Nabi Yunus yang ditelan ikan dalam Al-Qur'an",
        "Apa hukum riba menurut tafsir?",
    ]:
        target_cases.append(TargetCase("No template header", query, validate_no_template_header))

    for query in [
        "Apa itu riba?",
        "Apa hukum riba menurut Al-Qur'an?",
        "Kisah Nabi Yunus yang ditelan ikan dalam Al-Qur'an",
        "Apa hukum riba menurut tafsir?",
        "Berikan saya ayat 250 surah al Baqarah",
    ]:
        target_cases.append(TargetCase("Session-aware greeting", query, validate_session_aware_greeting))

    for query in [
        "Berikan saya ayat 250 surah al Baqarah",
        "Apa hukum riba menurut Al-Qur'an?",
        "Kisah Nabi Yunus yang ditelan ikan dalam Al-Qur'an",
        "Apa itu riba?",
        "Apa hukum riba menurut tafsir?",
    ]:
        target_cases.append(TargetCase("Citation alignment", query, validate_citation_alignment))

    for query in [
        "Berikan saya ayat 250 surah al Baqarah",
        "Apa hukum riba menurut Al-Qur'an?",
        "Kisah Nabi Yunus yang ditelan ikan dalam Al-Qur'an",
        "Apa itu riba?",
        "Apa hukum riba menurut tafsir?",
    ]:
        target_cases.append(TargetCase("Adaptive follow-up", query, validate_adaptive_follow_up))

    per_target_total: dict[str, int] = {}
    per_target_pass: dict[str, int] = {}

    for case in target_cases:
        per_target_total[case.target] = per_target_total.get(case.target, 0) + 1
        result = case.validator(case.query)
        label = f"{case.target} (variasi {per_target_total[case.target]}/5)"
        results.append(CheckResult(label, result.passed, result.detail))
        if result.passed:
            per_target_pass[case.target] = per_target_pass.get(case.target, 0) + 1

    print("=" * 100)
    print("AUTHENTICATED FINAL SMOKE TEST 5X (HTTP SSE + FIREBASE BEARER TOKEN)")
    print("=" * 100)

    passed = 0
    for idx, result in enumerate(results, start=1):
        status = "PASS" if result.passed else "FAIL"
        if result.passed:
            passed += 1
        print(f"{idx:02d}. [{status}] {result.name}")
        print(f"    {result.detail}")

    print("-" * 100)
    print(f"TOTAL: {passed}/{len(results)} checks passed")
    print("-" * 100)
    print("SUMMARY PER TARGET (5x VARIASI)")
    for target in sorted(per_target_total.keys()):
        target_pass = per_target_pass.get(target, 0)
        target_total = per_target_total[target]
        print(f"- {target}: {target_pass}/{target_total} PASS")
    print("=" * 100)

    if passed != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()