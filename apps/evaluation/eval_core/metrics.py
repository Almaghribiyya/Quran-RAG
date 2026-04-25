# Adaptasi Metrik Ragas untuk Domain Al-Qur'an (RAG)
#
# WHY:
# - Kita mendefinisikan metrik utama yang diperlukan untuk menjawab 
#   kebutuhan high-stakes: Faithfulness, Relevancy, dan Precision konteks.
# - Ragas membutuhkan LLM (Evaluator) dan Embeddings untuk menghitung ini.

import logging
import os
import warnings
from pathlib import Path
from functools import lru_cache
with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r"Importing .* from 'ragas\.metrics' is deprecated.*",
        category=DeprecationWarning,
    )
    from ragas.metrics import (
        faithfulness,
        answer_relevancy,
        context_precision,
    )
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
try:
    from langchain_groq import ChatGroq
except Exception:
    ChatGroq = None

from app.config import get_settings
from eval_core.constants import eval_settings

logger = logging.getLogger(__name__)
HF_CACHE_DIR = Path(__file__).resolve().parents[1] / ".hf_cache"

# Source of truth metrik RAGAS aktif untuk sistem high-stakes QA.
ACTIVE_RAGAS_METRICS = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
)


def _resolve_metric_name(metric) -> str:
    """Ambil nama metrik lintas versi ragas secara defensif."""
    value = getattr(metric, "name", "")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return metric.__class__.__name__.strip().lower()


def ensure_active_metrics_contract(metrics) -> None:
    """Pastikan evaluator benar-benar hanya memakai 3 metrik inti."""
    observed = tuple(_resolve_metric_name(metric) for metric in metrics)
    if observed == ACTIVE_RAGAS_METRICS:
        return

    observed_set = set(observed)
    expected_set = set(ACTIVE_RAGAS_METRICS)
    if observed_set == expected_set and len(observed) == len(ACTIVE_RAGAS_METRICS):
        return

    raise RuntimeError(
        "Kontrak metrik evaluasi tidak valid. "
        f"Expected={ACTIVE_RAGAS_METRICS}; Observed={observed}"
    )

@lru_cache(maxsize=1)
def get_evaluator_llm():
    """Bangun wrapper LLM evaluator berdasarkan provider yang dipilih."""
    backend_settings = get_settings()
    provider = (eval_settings.eval_llm_provider or "groq").strip().lower()

    if provider == "groq":
        if ChatGroq is None:
            raise RuntimeError(
                "langchain-groq belum terpasang. Install dependency evaluasi terlebih dahulu."
            )
        groq_key = (
            (os.getenv("EVAL_GROQ_API_KEY") or "").strip()
            or (os.getenv("GROQ_API_KEY") or "").strip()
            or (eval_settings.eval_groq_api_key or "").strip()
            or (backend_settings.groq_api_key or "").strip()
        )
        if not groq_key:
            raise RuntimeError(
                "GROQ_API_KEY belum tersedia. Set EVAL_GROQ_API_KEY atau GROQ_API_KEY."
            )
        llm = ChatGroq(
            model=eval_settings.eval_llm_model,
            api_key=groq_key,
            temperature=0.0,
            max_tokens=int(eval_settings.eval_llm_max_tokens),
            max_retries=int(eval_settings.eval_llm_client_max_retries),
        )
        return LangchainLLMWrapper(llm)

    if provider == "gemini":
        gemini_key = (
            (eval_settings.eval_gemini_api_key or "").strip()
            or (backend_settings.gemini_api_key or "").strip()
        )
        if not gemini_key:
            raise RuntimeError(
                "GEMINI_API_KEY belum tersedia. Set EVAL_GEMINI_API_KEY atau GEMINI_API_KEY."
            )
        llm = ChatGoogleGenerativeAI(
            model=eval_settings.eval_llm_model,
            google_api_key=gemini_key,
            temperature=0.0,
            max_output_tokens=int(eval_settings.eval_llm_max_tokens),
            max_retries=int(eval_settings.eval_llm_client_max_retries),
        )
        return LangchainLLMWrapper(llm)

    raise RuntimeError(
        f"Provider evaluator tidak didukung: {provider}. Gunakan 'groq' atau 'gemini'."
    )

def _configure_hf_cache_runtime() -> None:
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # Arahkan cache ke workspace agar tidak menulis ke home dir host.
    os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(HF_CACHE_DIR))
    # Jika cache sudah ada, pakai mode offline agar tidak HEAD request berulang.
    if eval_settings.eval_hf_offline_if_cached:
        snapshot_dir = HF_CACHE_DIR / "models--intfloat--multilingual-e5-base" / "snapshots"
        if snapshot_dir.exists():
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


@lru_cache(maxsize=1)
def get_evaluator_embeddings():
    """Membangun wrapper Embeddings Ragas (E5 Multilingual)."""
    _configure_hf_cache_runtime()
    embeddings = HuggingFaceEmbeddings(
        model_name=eval_settings.eval_embedding_model,
        cache_folder=str(HF_CACHE_DIR),
        model_kwargs={'device': 'cpu'}, # E5 ringan di CPU
    )
    return LangchainEmbeddingsWrapper(embeddings)

@lru_cache(maxsize=1)
def init_metrics():
    """Inisialisasi metrik Ragas dengan evaluator yang tepat."""
    llm = get_evaluator_llm()
    embeddings = get_evaluator_embeddings()

    # Metrik Faithfulness: Seberapa setia jawaban ke konteks ayat.
    faithfulness.llm = llm

    # Metrik Relevancy: Seberapa relevan jawaban ke pertanyaan.
    answer_relevancy.llm = llm
    answer_relevancy.embeddings = embeddings
    # Groq tidak mendukung multi-sample n>1 pada endpoint ini.
    answer_relevancy.strictness = 1

    # Metrik Context Precision: ketepatan konteks retrieval yang dipakai menjawab.
    context_precision.llm = llm
    if hasattr(context_precision, "strictness"):
        context_precision.strictness = 1

    metrics = [
        faithfulness,
        answer_relevancy,
        context_precision,
    ]
    ensure_active_metrics_contract(metrics)
    return metrics

# TODO: Tambahkan custom Faithfulness check khusus untuk Quran 
# (misal: verifikasi nomor ayat via regex)
