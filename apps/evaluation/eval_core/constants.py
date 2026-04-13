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
    # Default menggunakan Gemini sesuai stack utama proyek
    eval_llm_provider: str = "gemini" 
    eval_llm_model: str = "gemini-1.5-flash"
    
    # Embedding untuk metrik berbasis vektor (mis. answer_similarity)
    eval_embedding_model: str = "intfloat/multilingual-e5-base"
    
    # Dataset
    eval_dataset_path: str = "apps/evaluation/eval_dataset.json"
    eval_output_dir: str = "apps/evaluation/results"
    
    # Execution
    max_workers: int = 4
    request_timeout: int = 60

    model_config = SettingsConfigDict(
        env_file=".env", 
        env_prefix="EVAL_",
        extra="ignore"
    )

eval_settings = EvalSettings()
