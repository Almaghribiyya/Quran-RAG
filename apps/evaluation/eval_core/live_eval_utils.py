"""Util bersama untuk evaluasi live endpoint RAGAS.

WHY:
- Menghindari duplikasi logika parse SSE, retry policy, dan formatting context
  antara full runner dan quick runner.
"""

from __future__ import annotations

import json
import random
import time
from email.utils import parsedate_to_datetime
from typing import Any

import httpx


def clip_text(text: str, max_chars: int) -> str:
    value = (text or "").strip()
    if len(value) <= max_chars:
        return value
    return value[:max_chars].rstrip() + "..."


def parse_sse_payload(raw_text: str) -> dict[str, Any]:
    """Parse payload SSE endpoint /api/ask/stream menjadi bentuk final."""
    answer_buffer = ""
    references: list[dict[str, Any]] = []
    top_score = 0.0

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

        etype = str(event.get("type", ""))
        if etype == "referensi":
            references = event.get("referensi", []) or []
            top_score = float(event.get("skor_tertinggi", 0.0) or 0.0)
        elif etype == "token":
            answer_buffer += str(event.get("content", ""))
        elif etype == "complete":
            response = event.get("response", {}) or {}
            return {
                "jawaban_llm": response.get("jawaban_llm", answer_buffer),
                "referensi": response.get("referensi", references),
                "skor_tertinggi": response.get("skor_tertinggi", top_score),
            }

    return {
        "jawaban_llm": answer_buffer,
        "referensi": references,
        "skor_tertinggi": top_score,
    }


def is_retryable_status(status_code: int) -> bool:
    return status_code in {408, 409, 425, 429, 500, 502, 503, 504}


def parse_retry_after_seconds(value: str | None) -> float | None:
    if not value:
        return None
    raw = value.strip()
    if not raw:
        return None
    if raw.isdigit():
        return max(0.0, float(raw))
    try:
        dt = parsedate_to_datetime(raw)
        return max(0.0, dt.timestamp() - time.time())
    except Exception:
        return None


def compute_backoff_delay(
    attempt_index: int,
    *,
    base_delay_seconds: float,
    max_delay_seconds: float,
    jitter_seconds: float,
    honor_retry_after: bool = True,
    retry_after_seconds: float | None = None,
) -> float:
    base = max(0.1, float(base_delay_seconds))
    max_delay = max(base, float(max_delay_seconds))
    jitter = max(0.0, float(jitter_seconds))

    if honor_retry_after and retry_after_seconds is not None and retry_after_seconds > 0:
        bounded_retry_after = min(max_delay, retry_after_seconds)
        return bounded_retry_after + (random.uniform(0.0, jitter) if jitter > 0 else 0.0)

    delay = min(max_delay, base * (2 ** max(0, attempt_index)))
    return delay + (random.uniform(0.0, jitter) if jitter > 0 else 0.0)


def is_retryable_fetch_error(error: Exception, *, retryable_empty_sse: bool = True) -> bool:
    if isinstance(error, (httpx.TimeoutException, httpx.TransportError)):
        return True
    if isinstance(error, httpx.HTTPStatusError):
        return is_retryable_status(error.response.status_code)
    if retryable_empty_sse and "empty_sse_payload" in str(error).lower():
        return True
    return False


def build_contexts_from_references(
    references: list[dict[str, Any]],
    *,
    terjemahan_chars: int,
    tafsir_wajiz_chars: int,
    tafsir_tahlili_chars: int,
    wajiz_label: str = "Tafsir Wajiz",
    tahlili_label: str = "Tafsir Tahlili",
) -> list[str]:
    def _render_segment(label: str, value: str, max_chars: int) -> str:
        if max_chars <= 0:
            return ""
        clipped = clip_text(value or "", int(max_chars))
        if not clipped or clipped == "...":
            return ""
        return f"{label}: {clipped}"

    return [
        " ".join(
            segment for segment in [
                (
                    f"Surah {ref['surah']} Ayat {ref['ayat']}: "
                    f"{('Juz ' + str(ref.get('juz')) + ', ') if ref.get('juz') else ''}"
                    f"{('Halaman ' + str(ref.get('halaman')) + '. ') if ref.get('halaman') else ''}"
                    f"{clip_text(ref.get('terjemahan', ''), int(terjemahan_chars))}"
                ).strip(),
                _render_segment(
                    wajiz_label,
                    ref.get("tafsir_wajiz", ""),
                    int(tafsir_wajiz_chars),
                ),
                _render_segment(
                    tahlili_label,
                    ref.get("tafsir_tahlili", ""),
                    int(tafsir_tahlili_chars),
                ),
            ]
            if segment
        )
        for ref in references
    ]
