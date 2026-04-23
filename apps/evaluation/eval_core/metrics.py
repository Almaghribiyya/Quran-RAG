# Adaptasi Metrik Ragas untuk Domain Al-Qur'an (RAG)
#
# WHY:
# - Kita mendefinisikan metrik utama yang diperlukan untuk menjawab 
#   kebutuhan teologis: Faithfulness, Relevancy, dan Similarity.
# - Ragas membutuhkan LLM (Evaluator) dan Embeddings untuk menghitung ini.

import logging
import os
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    answer_similarity,
    context_precision,
    context_recall,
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
        )
        return LangchainLLMWrapper(llm)

    raise RuntimeError(
        f"Provider evaluator tidak didukung: {provider}. Gunakan 'groq' atau 'gemini'."
    )

def get_evaluator_embeddings():
    """Membangun wrapper Embeddings Ragas (E5 Multilingual)."""
    embeddings = HuggingFaceEmbeddings(
        model_name=eval_settings.eval_embedding_model,
        model_kwargs={'device': 'cpu'}, # E5 ringan di CPU
    )
    return LangchainEmbeddingsWrapper(embeddings)

def init_metrics():
    """Inisialisasi metrik Ragas dengan evaluator yang tepat."""
    llm = get_evaluator_llm()
    embeddings = get_evaluator_embeddings()
    
    # Metrik Faithfulness: Seberapa setia jawaban ke konteks ayat
    faithfulness.llm = llm
    
    # Metrik Relevancy: Seberapa relevan jawaban ke pertanyaan
    answer_relevancy.llm = llm
    answer_relevancy.embeddings = embeddings
    # Groq tidak mendukung multi-sample n>1 pada endpoint ini,
    # sehingga strictness dipaksa 1 untuk menghindari error "n must be at most 1".
    answer_relevancy.strictness = 1
    
    # Metrik Similarity: Kemiripan semantik jawaban AI vs Referensi Pakar
    answer_similarity.llm = llm
    answer_similarity.embeddings = embeddings
    
    # Metrik Context: Kualitas retrieval ayat
    context_precision.llm = llm
    context_precision.strictness = 1
    context_recall.llm = llm
    
    return [
        faithfulness,
        answer_relevancy,
        answer_similarity,
        context_precision,
        context_recall
    ]

# TODO: Tambahkan custom Faithfulness check khusus untuk Quran 
# (misal: verifikasi nomor ayat via regex)
