# WHY: Helper util dipisahkan agar pipeline tetap fokus pada orkestrasi, sementara
# parsing env/dataset/model setup dikelola di satu tempat.
# WARNING: Parsing .env harus backward compatible karena dipakai lintas environment.
# Ref: apps/backend/.env.example

# =======
# Imports
# =======

import json
import os
from pathlib import Path
from typing import Any

from .constants import (
    DEFAULT_EVAL_MODEL_FALLBACKS,
    REJECTION_FRAGMENTS,
)


# =====================
# Environment Utilities
# =====================


def _prepare_deepeval_env() -> None:
    # WHY: Telemetry dimatikan untuk menghindari noise/error di environment terbatas.
    """Matikan telemetry agar inisialisasi DeepEval tidak blocking di env terbatas."""
    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    os.environ.setdefault("DEEPEVAL_DISABLE_TELEMETRY", "1")


def load_dataset(path: str) -> list[dict]:
    # WHY: Loader mendukung dua format dataset agar transisi file lama tetap aman.
    """Muat dataset evaluasi dari JSON (list langsung atau key `test_cases`)."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    cases = data.get("test_cases", data)
    print(f"  Dataset dimuat: {len(cases)} kasus uji")
    return cases


def parse_env_value(raw: str) -> str:
    # WHY: Normalisasi ini mencegah token env rusak oleh quote/comment inline.
    """Normalisasi nilai environment dari baris `.env` mentah."""
    value = raw.strip()
    if "#" in value:
        value = value.split("#", 1)[0].strip()

    if (
        (value.startswith('"') and value.endswith('"'))
        or (value.startswith("'") and value.endswith("'"))
    ):
        value = value[1:-1].strip()

    return value


def load_key_from_backend_env(key_name: str) -> str:
    # WHY: Fallback ke backend/.env menjaga CLI evaluasi tetap praktis saat local run.
    """Ambil API key dari env aktif atau fallback membaca file backend `.env`."""
    value = os.environ.get(key_name, "").strip()
    if value:
        return value

    env_path = Path(__file__).resolve().parents[2] / "backend" / ".env"
    if not env_path.exists():
        return ""

    for line in env_path.read_text(encoding="utf-8").splitlines():
        if line.startswith(f"{key_name}="):
            raw_value = line.split("=", 1)[1]
            parsed = parse_env_value(raw_value)
            if parsed:
                os.environ[key_name] = parsed
            return parsed

    return ""


def is_rejection(jawaban: str) -> bool:
    # WHY: Rule berbasis fragmen menjaga deteksi rejection tetap deterministik.
    """Deteksi apakah jawaban termasuk pola penolakan domain."""
    lower = jawaban.lower()
    return any(frag.lower() in lower for frag in REJECTION_FRAGMENTS)


def parse_model_candidates(primary_model: str, raw_fallbacks: str) -> list[str]:
    # WHY: Deduplikasi kandidat mencegah percobaan evaluator yang sama berulang.
    """Bangun daftar kandidat model evaluator secara berurutan tanpa duplikasi."""
    candidates = [primary_model.strip()]
    if raw_fallbacks.strip():
        candidates.extend([m.strip() for m in raw_fallbacks.split(",") if m.strip()])
    else:
        candidates.extend(DEFAULT_EVAL_MODEL_FALLBACKS)

    seen: set[str] = set()
    ordered_unique: list[str] = []
    for model in candidates:
        key = model.lower()
        if key in seen:
            continue
        seen.add(key)
        ordered_unique.append(model)
    return ordered_unique


def build_deepeval_model(model_name: str) -> tuple[Any | None, str]:
    # WHY: Builder model memisahkan detail provider agar pipeline tetap provider-agnostic.
    """Inisialisasi model evaluator DeepEval berdasarkan provider model."""
    model_lower = model_name.lower()
    _prepare_deepeval_env()

    if "gemini" in model_lower:
        api_key = load_key_from_backend_env("GEMINI_API_KEY")
        if not api_key:
            return None, "GEMINI_API_KEY tidak ditemukan"
        try:
            from deepeval.models import GeminiModel

            pure_model_name = model_name.split("/", 1)[-1]
            model = GeminiModel(model=pure_model_name, api_key=api_key)
            os.environ.setdefault("GOOGLE_API_KEY", api_key)
            os.environ.setdefault("GEMINI_API_KEY", api_key)
            os.environ.setdefault("OPENAI_API_KEY", api_key)
            return model, ""
        except Exception as e:
            return None, f"Gagal inisialisasi GeminiModel: {e}"

    if model_lower.startswith("groq/"):
        api_key = load_key_from_backend_env("GROQ_API_KEY")
        if not api_key:
            return None, "GROQ_API_KEY tidak ditemukan"
        try:
            from deepeval.models import LiteLLMModel

            model = LiteLLMModel(model=model_name, api_key=api_key)
            os.environ.setdefault("GROQ_API_KEY", api_key)
            return model, ""
        except Exception as e:
            return None, f"Gagal inisialisasi LiteLLMModel Groq: {e}"

    return None, f"Provider model tidak didukung untuk DeepEval: {model_name}"


def has_valid_deepeval_scores(result: dict) -> bool:
    # WHY: Guard ini dipakai untuk memutuskan apakah perlu fallback evaluator.
    """Validasi minimal bahwa skor DeepEval terisi untuk dua metrik utama."""
    if not result:
        return False
    return bool(result.get("faithfulness_scores")) and bool(result.get("relevancy_scores"))
