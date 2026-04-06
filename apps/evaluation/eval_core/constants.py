# WHY: Semua konstanta lintas modul dipusatkan di satu file agar perubahan
# default tidak menyebar ke banyak lokasi dan mudah diaudit.
# WARNING: Ubah nilai default hanya jika dampak ke hasil evaluasi sudah dipahami.
# Ref: apps/evaluation/run_evaluation.py

# =======
# Imports
# =======

from pathlib import Path


# =========
# Constants
# =========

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
