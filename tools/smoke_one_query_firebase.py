import json
import re
from pathlib import Path

import firebase_admin
import requests
from firebase_admin import auth, credentials


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    cred_file = (
        root
        / "apps"
        / "backend"
        / "firebase-credentials.json"
        / "qur-an-rag-firebase-adminsdk-fbsvc-0a8669c4cd.json"
    )
    opts_file = root / "apps" / "frontend" / "lib" / "firebase_options.dart"

    content = opts_file.read_text(encoding="utf-8")
    match = re.search(
        r"static const FirebaseOptions windows = FirebaseOptions\([\s\S]*?apiKey:\s*'([^']+)'",
        content,
    )
    if not match:
        raise RuntimeError("Firebase apiKey tidak ditemukan")
    api_key = match.group(1)

    if not firebase_admin._apps:
        firebase_admin.initialize_app(
            credentials.Certificate(str(cred_file)), {"projectId": "qur-an-rag"}
        )

    custom_token = auth.create_custom_token("smoke-user").decode("utf-8")
    exchange_url = (
        "https://identitytoolkit.googleapis.com/v1/accounts:signInWithCustomToken"
        f"?key={api_key}"
    )
    resp = requests.post(
        exchange_url,
        json={"token": custom_token, "returnSecureToken": True},
        timeout=30,
    )
    resp.raise_for_status()
    id_token = resp.json().get("idToken")
    if not id_token:
        raise RuntimeError("idToken kosong")

    payload = {"pertanyaan": "Apa pesan utama Surah Ar-Rum ayat 39?", "top_k": 1}
    headers = {"Authorization": f"Bearer {id_token}"}
    response = requests.post(
        "http://localhost:8000/api/ask/stream",
        json=payload,
        headers=headers,
        timeout=120,
    )
    response.raise_for_status()

    answer = ""
    refs = []
    for line in response.text.splitlines():
        if not line.startswith("data:"):
            continue
        raw = line[5:].strip()
        if not raw:
            continue
        try:
            event = json.loads(raw)
        except Exception:
            continue
        event_type = str(event.get("type", ""))
        if event_type == "token":
            answer += str(event.get("content", ""))
        elif event_type == "referensi":
            refs = event.get("referensi", []) or []
        elif event_type == "complete":
            completed = event.get("response", {}) or {}
            answer = (completed.get("jawaban_llm") or answer).strip()
            refs = completed.get("referensi", refs)

    print("SMOKE_STATUS=OK")
    print(f"HTTP_STATUS={response.status_code}")
    print(f"ANSWER_LEN={len(answer)}")
    print(f"REF_COUNT={len(refs)}")
    if refs:
        first = refs[0]
        print(f"REF_1={first.get('surah')}:{first.get('ayat')}")
    print("ANSWER_PREVIEW=" + answer[:220].replace("\n", " "))


if __name__ == "__main__":
    main()
