"""Konstanta bersama untuk modul evaluasi.

Aturan komentar file ini:
- Simpan konstanta yang dipakai lintas modul agar tidak duplikatif.
- Perubahan nilai default harus mempertimbangkan dampak ke stabilitas evaluasi.
"""

from pathlib import Path

REJECTION_FRAGMENTS = [
    "tidak menemukan ayat Al-Qur'an yang cukup relevan",
    "Sistem belum memiliki data ayat yang cukup",
]

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

DEFAULT_EVAL_MODEL_FALLBACKS = [
    "groq/llama-3.3-70b-versatile",
    "groq/qwen/qwen3-32b",
    "groq/openai/gpt-oss-120b",
    "groq/openai/gpt-oss-20b",
    "groq/llama-3.1-8b-instant",
]
