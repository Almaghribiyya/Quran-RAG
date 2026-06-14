# Konfigurasi Evaluasi Ragas
#
# WHY:
# - Memisahkan pengaturan evaluasi dari logika eksekusi agar parameter 
#   seperti LLM evaluator dan batch size mudah diubah tanpa menyentuh kode.
#
# Referensi & Dependensi:
# - Pydantic Settings: https://docs.pydantic.dev/latest/concepts/pydantic_settings/
# - Ragas Metrics: https://docs.ragas.io/en/stable/concepts/metrics/index.html

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class EvalSettings(BaseSettings):
    # API Backend Target
    target_api_url: str = "http://localhost:8000"
    
    # LLM Evaluator (Ragas butuh LLM untuk menghitung metrik tertentu)
    # Menggunakan nama env yang sama seperti backend agar satu sumber konfigurasi.
    llm_provider: str = Field("openai", alias="LLM_PROVIDER")
    llm_primary_model: str = Field("gpt-4o-mini", alias="LLM_PRIMARY_MODEL")
    openai_api_key: str = Field("", alias="OPENAI_API_KEY")
    groq_api_key: str = Field("", alias="GROQ_API_KEY")
    gemini_api_key: str = Field("", alias="GEMINI_API_KEY")
    
    # Embedding untuk metrik berbasis vektor (mis. answer_relevancy).
    eval_embedding_model: str = "intfloat/multilingual-e5-base"
    eval_hf_offline_if_cached: bool = True
    eval_clear_proxy_for_model_downloads: bool = True
    
    # Dataset
    # Gunakan satu dataset evaluasi terpadu agar tidak ada duplikasi source of truth.
    eval_dataset_path: str = "apps/evaluation/eval_dataset.json"
    eval_output_dir: str = "apps/evaluation/results"
    
    # Execution
    # Why: Default dibuat ringan agar runner tetap fokus pada inti sistem dan
    # tidak menghabiskan waktu berlama-lama pada retry atau worker yang banyak.
    max_workers: int = 1
    request_timeout: int = 120
    ragas_max_retries: int = 2
    ragas_max_wait_seconds: int = 20
    ragas_log_tenacity: bool = False
    ragas_profile_header: str = "X-Client-Profile"
    ragas_profile_value: str = "eval"
    eval_api_concurrency: int = 1
    eval_api_queue_max_size: int = 8
    eval_http_timeout_seconds: float = 45.0
    eval_request_interval_seconds: float = 0.0
    eval_preflight_attempts: int = 2
    eval_preflight_base_delay_seconds: float = 0.5
    eval_preflight_max_delay_seconds: float = 3.0
    eval_fetch_retry_attempts: int = 2
    eval_fetch_retry_base_delay_seconds: float = 0.8
    eval_fetch_retry_max_delay_seconds: float = 5.0
    eval_fetch_retry_jitter_seconds: float = 0.2
    eval_fetch_retry_honor_retry_after: bool = True
    eval_metric_repair_enabled: bool = False
    eval_metric_repair_passes: int = 0
    eval_metric_repair_delay_seconds: float = 0.0
    eval_metric_repair_max_retries: int = 2
    eval_faithfulness_use_hhem: bool = False
    eval_hhem_device: str = "cpu"
    eval_hhem_batch_size: int = 8
    eval_context_terjemahan_chars: int = 160
    eval_context_tafsir_wajiz_chars: int = 100
    eval_context_tafsir_tahlili_chars: int = 0
    eval_llm_max_tokens: int = 4096
    eval_llm_client_max_retries: int = 2
    # Default hanya memproses subset inti agar evaluasi tetap ringan.
    max_positive_cases: int = 6
    eval_expected_ragas_cases: int = 15

    # Gate kualitas minimum metrik inti.
    enforce_metric_guardrail: bool = True
    # Why 0.65: Sebagai tolak ukur moderat; memberikan toleransi untuk fluktuasi 
    # atau format jawaban dinamis dari LLM, namun tetap cukup ketat untuk menggagalkan 
    # jawaban yang benar-benar melenceng atau berhalusinasi parah.
    min_faithfulness: float = 0.65
    min_answer_relevancy: float = 0.65
    min_context_precision: float = 0.65

    model_config = SettingsConfigDict(
        env_file=str(Path(__file__).resolve().parents[2] / "backend" / ".env"), 
        env_prefix="EVAL_",
        extra="ignore"
    )

eval_settings = EvalSettings()
