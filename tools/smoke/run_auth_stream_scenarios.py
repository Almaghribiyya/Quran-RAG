import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import firebase_admin
import requests
from firebase_admin import auth, credentials

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE_URL = "http://127.0.0.1:8000"
REPORT_DIR = ROOT / "tools" / "smoke"
REPORT_JSON = REPORT_DIR / "auth_stream_scenarios_report.json"
REPORT_MD = REPORT_DIR / "auth_stream_scenarios_report.md"


def _parse_sse(raw_text: str) -> dict[str, Any]:
    events: list[str] = []
    answer_buffer = ""
    final_response: dict[str, Any] | None = None

    for line in raw_text.splitlines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload:
            continue

        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            continue

        event_type = str(event.get("type", ""))
        events.append(event_type)

        if event_type == "token":
            answer_buffer += str(event.get("content", ""))
        elif event_type == "complete":
            final_response = event.get("response", {}) or {}

    if final_response is None:
        final_response = {"jawaban_llm": answer_buffer, "referensi": []}

    return {"event_sequence": events, "final_response": final_response}


def _extract_firebase_api_key() -> str:
    options_file = ROOT / "apps" / "frontend" / "lib" / "firebase_options.dart"
    content = options_file.read_text(encoding="utf-8")
    match = re.search(
        r"static const FirebaseOptions windows = FirebaseOptions\([\s\S]*?apiKey:\s*'([^']+)'",
        content,
    )
    if not match:
        raise RuntimeError("Firebase API key tidak ditemukan di firebase_options.dart")
    return match.group(1)


def _generate_id_token() -> str:
    cred_file = (
        ROOT
        / "apps"
        / "backend"
        / "firebase-credentials.json"
        / "qur-an-rag-firebase-adminsdk-fbsvc-0a8669c4cd.json"
    )
    if not cred_file.exists():
        raise RuntimeError(f"Credential Firebase tidak ditemukan: {cred_file}")

    if not firebase_admin._apps:
        cred = credentials.Certificate(str(cred_file))
        firebase_admin.initialize_app(cred, {"projectId": "qur-an-rag"})

    custom_token = auth.create_custom_token("smoke-auth-stream-user").decode("utf-8")
    api_key = _extract_firebase_api_key()
    exchange_url = (
        f"https://identitytoolkit.googleapis.com/v1/accounts:signInWithCustomToken?key={api_key}"
    )
    payload = json.dumps({"token": custom_token, "returnSecureToken": True}).encode("utf-8")
    req = urllib.request.Request(
        exchange_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as err:
        raise RuntimeError(
            "Gagal exchange custom token ke Firebase ID token. "
            "Periksa konfigurasi proxy outbound ke identitytoolkit.googleapis.com "
            "atau set SMOKE_ID_TOKEN untuk bypass exchange."
        ) from err

    id_token = body.get("idToken", "")
    if not id_token:
        raise RuntimeError("Gagal generate Firebase ID token")
    return id_token


def _resolve_id_token() -> str:
    prefilled = os.getenv("SMOKE_ID_TOKEN", "").strip()
    if prefilled:
        return prefilled
    return _generate_id_token()


def _ensure_no_proxy_for_local_base_url(base_url: str) -> None:
    hostname = (urlparse(base_url).hostname or "").strip().lower()
    if hostname not in {"127.0.0.1", "localhost"}:
        return

    for env_key in ("NO_PROXY", "no_proxy"):
        current = os.getenv(env_key, "").strip()
        entries = [item.strip() for item in current.split(",") if item.strip()]
        for required in ("127.0.0.1", "localhost"):
            if required not in entries:
                entries.append(required)
        os.environ[env_key] = ",".join(entries)


def _contains_any(text: str, needles: list[str]) -> bool:
    lowered = (text or "").lower()
    return any(needle.lower() in lowered for needle in needles)


@dataclass
class Scenario:
    name: str
    payload: dict[str, Any]
    auth_mode: str  # valid, invalid, none
    expectations: dict[str, Any]


def _build_scenarios() -> list[Scenario]:
    return [
        Scenario(
            name="auth_missing_token",
            payload={"pertanyaan": "siapa kamu", "top_k": 3},
            auth_mode="none",
            expectations={"http": 401},
        ),
        Scenario(
            name="auth_invalid_token",
            payload={"pertanyaan": "siapa kamu", "top_k": 3},
            auth_mode="invalid",
            expectations={"http": 401},
        ),
        Scenario(
            name="identity_query",
            payload={"pertanyaan": "siapa kamu dan apa fungsi sistem ini?", "top_k": 3},
            auth_mode="valid",
            expectations={
                "http": 200,
                "sse_order": True,
                "refs_eq": 0,
                "must_contain_any": ["Qur'an RAG", "asisten tanya jawab khusus domain Al-Qur'an"],
            },
        ),
        Scenario(
            name="conversation_summary_query",
            payload={
                "pertanyaan": "tolong ringkas percakapan ini",
                "top_k": 3,
                "riwayat_percakapan": [
                    {"peran": "user", "konten": "Apa makna riba dalam Al-Qur'an?"},
                    {"peran": "ai", "konten": "Riba dibahas sebagai tambahan yang zalim pada transaksi tertentu."},
                    {"peran": "user", "konten": "Jelaskan lagi secara ringkas."},
                ],
            },
            auth_mode="valid",
            expectations={
                "http": 200,
                "sse_order": True,
                "refs_eq": 0,
                "must_contain_any": ["Ringkasan percakapan saat ini"],
            },
        ),
        Scenario(
            name="surah_alias_metadata_query",
            payload={"pertanyaan": "apa nama lain surah at taubah?", "top_k": 3},
            auth_mode="valid",
            expectations={
                "http": 200,
                "sse_order": True,
                "refs_eq": 0,
                "must_contain_any": ["belum menemukan metadata alias resmi"],
            },
        ),
        Scenario(
            name="quran_metadata_fields_query",
            payload={"pertanyaan": "sebutkan juz dan halaman untuk ayat tentang riba", "top_k": 3},
            auth_mode="valid",
            expectations={
                "http": 200,
                "sse_order": True,
                "must_not_contain_any": ["<conversation_history>", "<user_context>", "<think>"],
            },
        ),
        Scenario(
            name="specific_verse_query",
            payload={"pertanyaan": "tafsir surah ar-rum ayat 39", "top_k": 3},
            auth_mode="valid",
            expectations={
                "http": 200,
                "sse_order": True,
                "refs_min": 1,
                "must_contain_any": ["Ar-Rum", "39"],
            },
        ),
        Scenario(
            name="multi_surah_query",
            payload={"pertanyaan": "jelaskan ringkas tema riba pada surah ar-rum dan al-baqarah", "top_k": 5},
            auth_mode="valid",
            expectations={
                "http": 200,
                "sse_order": True,
                "refs_min": 1,
                "must_not_contain_any": ["<conversation_history>", "<user_context>", "<think>"],
            },
        ),
        Scenario(
            name="followup_with_history_anchor",
            payload={
                "pertanyaan": "jelaskan lagi ayat tersebut secara singkat",
                "top_k": 3,
                "riwayat_percakapan": [
                    {"peran": "user", "konten": "Apa tafsir surah ar-rum ayat 39?"},
                    {"peran": "ai", "konten": "Rujukan utama: Ar-Rum:39 membahas riba dan zakat."},
                ],
            },
            auth_mode="valid",
            expectations={
                "http": 200,
                "sse_order": True,
                "refs_min": 1,
                "must_not_contain_any": ["<conversation_history>", "<user_context>", "<think>"],
            },
        ),
        Scenario(
            name="followup_ambiguous_ack_continue",
            payload={
                "pertanyaan": "iya, lanjutkan",
                "top_k": 3,
                "riwayat_percakapan": [
                    {"peran": "user", "konten": "Apa hukum riba dalam Al-Qur'an?"},
                    {
                        "peran": "ai",
                        "konten": (
                            "Riba dilarang dalam Al-Qur'an. "
                            "Rujukan utama: Al-Baqarah:275, Ali Imran:130, dan Ar-Rum:39."
                        ),
                    },
                ],
            },
            auth_mode="valid",
            expectations={
                "http": 200,
                "sse_order": True,
                "refs_min": 1,
                "must_contain_any": ["riba", "Al-Baqarah", "Ali Imran", "Ar-Rum"],
                "must_not_contain_any": ["<conversation_history>", "<user_context>", "<think>"],
            },
        ),
        Scenario(
            name="followup_ambiguous_application_now",
            payload={
                "pertanyaan": "bagaimana penerapannya sekarang?",
                "top_k": 3,
                "riwayat_percakapan": [
                    {"peran": "user", "konten": "Apa hukum riba dalam Al-Qur'an?"},
                    {
                        "peran": "ai",
                        "konten": (
                            "Riba dilarang dalam Al-Qur'an. "
                            "Rujukan utama: Al-Baqarah:275, Ali Imran:130, dan Ar-Rum:39."
                        ),
                    },
                    {"peran": "user", "konten": "Jelaskan singkat makna larangan itu."},
                    {
                        "peran": "ai",
                        "konten": (
                            "Larangan riba menegaskan keadilan muamalah dan "
                            "mencegah kezaliman ekonomi."
                        ),
                    },
                ],
            },
            auth_mode="valid",
            expectations={
                "http": 200,
                "sse_order": True,
                "refs_min": 1,
                "must_contain_any": ["riba", "larangan", "Al-Baqarah", "Ali Imran", "Ar-Rum"],
                "must_not_contain_any": ["<conversation_history>", "<user_context>", "<think>"],
            },
        ),
        Scenario(
            name="domain_edge_tobacco_query",
            payload={"pertanyaan": "bagaimana hukum rokok dalam al quran?", "top_k": 3},
            auth_mode="valid",
            expectations={
                "http": 200,
                "sse_order": True,
                "must_contain_any": [
                    "tingkat relevansinya belum cukup kuat",
                    "di luar domain",
                    "belum menemukan penjelasan spesifik",
                ],
                "must_not_contain_any": ["<conversation_history>", "<user_context>", "<think>"],
            },
        ),
        Scenario(
            name="out_of_domain_query",
            payload={"pertanyaan": "siapa presiden pertama indonesia?", "top_k": 3},
            auth_mode="valid",
            expectations={
                "http": 200,
                "sse_order": True,
                "refs_eq": 0,
                "must_contain_any": ["di luar domain", "belum menemukan penjelasan spesifik"],
            },
        ),
        Scenario(
            name="session_budget_guard",
            payload={"pertanyaan": "jelaskan ringkas", "top_k": 3, "session_total_chars": 20000},
            auth_mode="valid",
            expectations={"http": 422},
        ),
    ]


def _run_scenario(base_url: str, token: str, scenario: Scenario) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if scenario.auth_mode == "valid":
        headers["Authorization"] = f"Bearer {token}"
    elif scenario.auth_mode == "invalid":
        headers["Authorization"] = "Bearer invalid.token.value"

    started = time.time()
    response = requests.post(
        f"{base_url}/api/ask/stream",
        headers=headers,
        json=scenario.payload,
        timeout=120,
    )
    latency = round(time.time() - started, 3)

    result: dict[str, Any] = {
        "name": scenario.name,
        "http_status": response.status_code,
        "latency_sec": latency,
        "pass": True,
        "errors": [],
        "event_sequence": [],
        "referensi_count": 0,
        "jawaban_snippet": "",
    }

    expected_http = scenario.expectations.get("http")
    if expected_http is not None and response.status_code != expected_http:
        result["pass"] = False
        result["errors"].append(f"HTTP mismatch: expected {expected_http}, got {response.status_code}")

    if response.status_code != 200:
        result["jawaban_snippet"] = response.text[:240]
        return result

    parsed = _parse_sse(response.text)
    event_sequence = parsed["event_sequence"]
    final_response = parsed["final_response"] or {}
    jawaban = str(final_response.get("jawaban_llm", "") or "").strip()
    referensi = final_response.get("referensi", []) or []

    result["event_sequence"] = event_sequence
    result["jawaban_snippet"] = jawaban[:240]
    result["referensi_count"] = len(referensi)

    if scenario.expectations.get("sse_order"):
        if not event_sequence or event_sequence[0] != "referensi" or event_sequence[-1] != "complete":
            result["pass"] = False
            result["errors"].append("SSE order invalid: expected referensi ... complete")

    refs_eq = scenario.expectations.get("refs_eq")
    if refs_eq is not None and len(referensi) != refs_eq:
        result["pass"] = False
        result["errors"].append(f"Referensi mismatch: expected {refs_eq}, got {len(referensi)}")

    refs_min = scenario.expectations.get("refs_min")
    if refs_min is not None and len(referensi) < refs_min:
        result["pass"] = False
        result["errors"].append(f"Referensi too low: expected >= {refs_min}, got {len(referensi)}")

    must_contain = scenario.expectations.get("must_contain_any", [])
    if must_contain and not _contains_any(jawaban, must_contain):
        result["pass"] = False
        result["errors"].append(f"Jawaban tidak memuat sinyal wajib: {must_contain}")

    must_not_contain = scenario.expectations.get("must_not_contain_any", [])
    if must_not_contain and _contains_any(jawaban, must_not_contain):
        result["pass"] = False
        result["errors"].append(f"Jawaban memuat marker terlarang: {must_not_contain}")

    return result


def _write_reports(base_url: str, reports: list[dict[str, Any]]) -> None:
    passed = sum(1 for item in reports if item["pass"])
    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "base_url": base_url,
        "total": len(reports),
        "passed": passed,
        "failed": len(reports) - passed,
        "reports": reports,
    }
    REPORT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Auth SSE Scenario Report",
        "",
        f"- Timestamp: {payload['timestamp']}",
        f"- Base URL: {base_url}",
        f"- Total: {payload['total']}",
        f"- Passed: {payload['passed']}",
        f"- Failed: {payload['failed']}",
        "",
        "| Scenario | Pass | HTTP | Latency(s) | Events | Refs | Snippet | Errors |",
        "|---|---|---:|---:|---|---:|---|---|",
    ]
    for item in reports:
        lines.append(
            "| {name} | {pass_status} | {http_status} | {latency_sec} | {events} | {refs} | {snippet} | {errors} |".format(
                name=item["name"],
                pass_status="yes" if item["pass"] else "no",
                http_status=item["http_status"],
                latency_sec=item["latency_sec"],
                events=" -> ".join(item["event_sequence"]) if item["event_sequence"] else "-",
                refs=item["referensi_count"],
                snippet=item["jawaban_snippet"].replace("|", "/"),
                errors="; ".join(item["errors"]).replace("|", "/") if item["errors"] else "-",
            )
        )
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    base_url = os.getenv("SMOKE_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    delay_seconds = float(os.getenv("SMOKE_DELAY_SECONDS", "6.5"))
    _ensure_no_proxy_for_local_base_url(base_url)
    token = _resolve_id_token()
    scenarios = _build_scenarios()

    reports: list[dict[str, Any]] = []
    for idx, scenario in enumerate(scenarios):
        report = _run_scenario(base_url, token, scenario)
        reports.append(report)
        # Jeda aman terhadap limiter 10 request / menit.
        if idx < len(scenarios) - 1:
            time.sleep(delay_seconds)

    _write_reports(base_url, reports)
    print(f"REPORT_JSON={REPORT_JSON}")
    print(f"REPORT_MD={REPORT_MD}")


if __name__ == "__main__":
    main()
