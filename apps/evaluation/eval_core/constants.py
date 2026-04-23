# Konfigurasi Evaluasi Ragas
#
# WHY:
# - Memisahkan pengaturan evaluasi dari logika eksekusi agar parameter 
#   seperti LLM evaluator dan batch size mudah diubah tanpa menyentuh kode.

import os
from pydantic_settings import BaseSettings, SettingsConfigDict

class EvalSettings(BaseSettings):
    # API Backend Target
    target_api_url: str = "http://localhost:8000"
    
    # LLM Evaluator (Ragas butuh LLM untuk menghitung metrik tertentu)
    # Default diarahkan ke Groq + model open-weights agar tidak tergantung limit Gemini.
    eval_llm_provider: str = "groq"
    eval_llm_model: str = "qwen/qwen3-32b"
    eval_groq_api_key: str = ""
    eval_gemini_api_key: str = ""
    
    # Embedding untuk metrik berbasis vektor (mis. answer_similarity)
    eval_embedding_model: str = "intfloat/multilingual-e5-base"
    
    # Dataset
    # Gunakan satu dataset evaluasi terpadu agar tidak ada duplikasi source of truth.
    eval_dataset_path: str = "apps/evaluation/eval_dataset.json"
    eval_output_dir: str = "apps/evaluation/results"
    
    # Execution
    max_workers: int = 1
    request_timeout: int = 180
    # 0 berarti jalankan semua kasus positif dari dataset.
    max_positive_cases: int = 0

    model_config = SettingsConfigDict(
        env_file=".env", 
        env_prefix="EVAL_",
        extra="ignore"
    )

eval_settings = EvalSettings()
