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
    
    # Embedding untuk metrik berbasis vektor (mis. answer_relevancy).
    eval_embedding_model: str = "intfloat/multilingual-e5-base"
    eval_hf_offline_if_cached: bool = True
    
    # Dataset
    # Gunakan satu dataset evaluasi terpadu agar tidak ada duplikasi source of truth.
    eval_dataset_path: str = "apps/evaluation/eval_dataset.json"
    eval_output_dir: str = "apps/evaluation/results"
    
    # Execution
    max_workers: int = 1
    request_timeout: int = 180
    ragas_max_retries: int = 3
    ragas_profile_header: str = "X-Client-Profile"
    ragas_profile_value: str = "eval"
    eval_api_concurrency: int = 1
    eval_api_queue_max_size: int = 12
    eval_fetch_retry_attempts: int = 4
    eval_fetch_retry_base_delay_seconds: float = 1.0
    eval_fetch_retry_max_delay_seconds: float = 12.0
    eval_fetch_retry_jitter_seconds: float = 0.6
    eval_context_terjemahan_chars: int = 280
    eval_context_tafsir_wajiz_chars: int = 180
    eval_context_tafsir_tahlili_chars: int = 260
    eval_llm_max_tokens: int = 1536
    eval_llm_client_max_retries: int = 5
    # Mode cepat default: jalankan inti skenario dulu (7 kasus pertama terkurasi).
    # Set 0 jika ingin menilai seluruh kasus positif pada run final.
    max_positive_cases: int = 7

    # Gate kualitas minimum metrik inti.
    enforce_metric_guardrail: bool = True
    min_faithfulness: float = 0.75
    min_answer_relevancy: float = 0.70
    min_context_precision: float = 0.70

    model_config = SettingsConfigDict(
        env_file=".env", 
        env_prefix="EVAL_",
        extra="ignore"
    )

eval_settings = EvalSettings()
