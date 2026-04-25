# Konfigurasi Evaluasi Ragas
#
# WHY:
# - Memisahkan pengaturan evaluasi dari logika eksekusi agar parameter 
#   seperti LLM evaluator dan batch size mudah diubah tanpa menyentuh kode.

from pydantic_settings import BaseSettings, SettingsConfigDict

class EvalSettings(BaseSettings):
    # API Backend Target
    target_api_url: str = "http://localhost:8000"
    
    # LLM Evaluator (Ragas butuh LLM untuk menghitung metrik tertentu)
    # Default final disiapkan untuk Gemini 2.5 Flash.
    eval_llm_provider: str = "gemini"
    eval_llm_model: str = "gemini-2.5-flash"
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
    request_timeout: int = 240
    ragas_max_retries: int = 5
    ragas_profile_header: str = "X-Client-Profile"
    ragas_profile_value: str = "eval"
    eval_api_concurrency: int = 1
    eval_api_queue_max_size: int = 12
    eval_http_timeout_seconds: float = 90.0
    eval_request_interval_seconds: float = 0.65
    eval_preflight_attempts: int = 4
    eval_preflight_base_delay_seconds: float = 1.0
    eval_preflight_max_delay_seconds: float = 8.0
    eval_fetch_retry_attempts: int = 5
    eval_fetch_retry_base_delay_seconds: float = 1.2
    eval_fetch_retry_max_delay_seconds: float = 20.0
    eval_fetch_retry_jitter_seconds: float = 0.8
    eval_fetch_retry_honor_retry_after: bool = True
    eval_context_terjemahan_chars: int = 280
    eval_context_tafsir_wajiz_chars: int = 180
    eval_context_tafsir_tahlili_chars: int = 260
    eval_llm_max_tokens: int = 1536
    eval_llm_client_max_retries: int = 8
    # Full-run default: proses seluruh kasus RAGAS eligible.
    # Set >0 hanya jika ingin membatasi subset untuk trial khusus.
    max_positive_cases: int = 0
    eval_expected_ragas_cases: int = 10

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
