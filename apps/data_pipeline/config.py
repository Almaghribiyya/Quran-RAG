import os
from pydantic_settings import BaseSettings, SettingsConfigDict

class DataPipelineSettings(BaseSettings):
    """
    Konfigurasi terpusat untuk data pipeline menggunakan Pydantic Settings.
    Mendukung pembacaan dari file .env secara otomatis.
    """
    # Qdrant Database
    QDRANT_URL: str = "http://localhost:6333"
    COLLECTION_NAME: str = "quran_hybrid_collection"
    
    # Model Configuration
    EMBEDDING_MODEL: str = "intfloat/multilingual-e5-base"
    SPARSE_MODEL: str = "prithivida/Splade_PP_en_v1"
    EMBEDDING_DIM: int = 768
    EMBEDDING_DEVICE: str = "cpu"
    
    # Data Paths
    DATASET_PATH: str = "quran_hybrid_dataset.json"
    PROGRESS_PATH: str = "chunking_progress.json"
    
    # Ingestion Settings
    KEMENAG_API_TOKEN: str = ""
    BATCH_SIZE: int = 64
    
    # Chunking Settings (if needed in future)
    CHUNK_SIZE: int = 1500
    CHUNK_OVERLAP: int = 200

    model_config = SettingsConfigDict(
        env_file=".env", 
        env_file_encoding="utf-8",
        extra="ignore"
    )

settings = DataPipelineSettings()
