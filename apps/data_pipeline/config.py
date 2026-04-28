"""
Why: File ini berfungsi sebagai pusat konfigurasi untuk seluruh script di dalam data pipeline (seperti ingestion dan chunking).
Kegunaan & Manfaat: Menghindari hardcoding parameter-parameter penting. Dengan menggunakan Pydantic Settings, variabel lingkungan (environment variables) dari file .env secara otomatis termuat, tervalidasi, dan memiliki tipe data yang kuat (strongly-typed).

Referensi & Dependensi:
- Pydantic Settings: https://docs.pydantic.dev/latest/concepts/pydantic_settings/
- Python OS Module: https://docs.python.org/3/library/os.html
- Qdrant Collection Params: https://qdrant.tech/documentation/concepts/collections/
- Model e5-base: https://huggingface.co/intfloat/multilingual-e5-base
"""

import os
from pydantic_settings import BaseSettings, SettingsConfigDict

class DataPipelineSettings(BaseSettings):
    """
    Konfigurasi terpusat untuk data pipeline menggunakan Pydantic Settings.
    Tujuan: Menampung seluruh konstanta (database URL, tipe model, path file) dan memuatnya secara dinamis dari environment.
    """
    # Qdrant Database
    QDRANT_URL: str = "http://localhost:6333"
    COLLECTION_NAME: str = "quran_hybrid_collection"
    
    # Model Configuration
    EMBEDDING_MODEL: str = "intfloat/multilingual-e5-base"
    # Why 768: Ini adalah dimensi output mutlak dari model arsitektur e5-base, 
    # wajib sama dengan konfigurasi collection di Qdrant agar vektor bisa masuk.
    EMBEDDING_DIM: int = 768
    EMBEDDING_DEVICE: str = "cpu"
    
    # Data Paths
    DATASET_PATH: str = "quran_hybrid_dataset.json"
    PROGRESS_PATH: str = "chunking_progress.json"
    
    # Ingestion Settings
    KEMENAG_API_TOKEN: str = ""
    # Why 64: Nilai batch 64 menyeimbangkan kecepatan processing (pengumpulan dataset) 
    # dan konsumsi memori saat komputasi embedding di CPU/RAM lokal agar tidak OOM.
    BATCH_SIZE: int = 64
    
    # Chunking Settings (if needed in future)
    # Why 1500 & 200: Ukuran chunk 1500 karakter dengan overlap 200 cukup 
    # ideal untuk memuat satu hingga dua ayat Al-Qur'an lengkap beserta terjemah 
    # dan tafsir ringkasnya tanpa memotong konteks secara ekstrem di tengah kalimat.
    CHUNK_SIZE: int = 1500
    CHUNK_OVERLAP: int = 200

    model_config = SettingsConfigDict(
        env_file=".env", 
        env_file_encoding="utf-8",
        extra="ignore"
    )

settings = DataPipelineSettings()


