# Adaptasi Metrik Ragas untuk Domain Al-Qur'an (RAG)
#
# WHY:
# - Kita mendefinisikan metrik utama yang diperlukan untuk menjawab 
#   kebutuhan teologis: Faithfulness, Relevancy, dan Similarity.
# - Ragas membutuhkan LLM (Evaluator) dan Embeddings untuk menghitung ini.

import logging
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

from app.config import settings
from apps.evaluation.eval_core.constants import eval_settings

logger = logging.getLogger(__name__)

def get_evaluator_llm():
    """Membangun wrapper LLM Ragas menggunakan Google Gemini."""
    llm = ChatGoogleGenerativeAI(
        model=eval_settings.eval_llm_model,
        google_api_key=settings.gemini_api_key,
        temperature=0.0, # Evaluasi harus deterministik
    )
    return LangchainLLMWrapper(llm)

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
    
    # Metrik Similarity: Kemiripan semantik jawaban AI vs Referensi Pakar
    answer_similarity.llm = llm
    answer_similarity.embeddings = embeddings
    
    # Metrik Context: Kualitas retrieval ayat
    context_precision.llm = llm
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
