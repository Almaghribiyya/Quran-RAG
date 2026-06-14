"""
Why: File ini mengelola pembuatan (building) client Language Model (LLM) secara dinamis berdasarkan penyedia (provider) yang dipilih.
Kegunaan & Manfaat: Menyediakan fungsi pabrikasi (Factory Pattern) terpusat untuk menginisialisasi objek Chat Model dari berbagai vendor (OpenAI, Gemini, Groq). File ini merupakan komponen inti dalam fase "Generation" pada arsitektur RAG untuk menghasilkan respons berbasis teks.

Referensi & Dependensi:
- LangChain Chat Models: https://python.langchain.com/docs/integrations/chat/
- OpenAI API Client: https://platform.openai.com/docs/
- Google GenAI SDK: https://ai.google.dev/gemini-api/docs
- Groq Cloud Documentation: https://console.groq.com/docs
"""

from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI

# Mekanisme pencegahan crash (fail-safe) jika library langchain-groq opsional tidak terinstal di lingkungan runtime.
try:
    from langchain_groq import ChatGroq
except Exception:
    ChatGroq = None

from app.config import Settings


def build_llm_client(settings: Settings, provider: str, model: str):
    """
    Menginisialisasi dan mengonfigurasi objek client LLM sesuai dengan provider yang ditentukan.
    Tujuan: Menyediakan abstraksi instansiasi model bahasa yang seragam agar sistem dapat berganti vendor LLM secara fleksibel melalui konfigurasi runtime.
    """
    if provider == "openai":
        # Validasi ketersediaan kredensial OpenAI sebelum melakukan instansiasi (fail-fast).
        if not settings.openai_api_key:
            raise RuntimeError(
                "Provider 'openai' dipilih tetapi OPENAI_API_KEY belum di-set."
            )
        return ChatOpenAI(
            model=model,
            api_key=settings.openai_api_key,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_output_tokens,
        )
        
    if provider == "gemini":
        # Validasi ketersediaan kredensial Google Gemini sebelum melakukan instansiasi (fail-fast).
        if not settings.gemini_api_key:
            raise RuntimeError(
                "Provider 'gemini' dipilih tetapi GEMINI_API_KEY belum di-set."
            )
        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=settings.gemini_api_key,
            temperature=settings.llm_temperature,
            max_output_tokens=settings.llm_max_output_tokens,
        )
        
    if provider == "groq":
        # Memastikan paket dependensi pihak ketiga sudah terpasang sebelum mengeksekusi inisialisasi Groq.
        if ChatGroq is None:
            raise RuntimeError(
                "Provider 'groq' dipilih tetapi paket langchain-groq belum terpasang."
            )
        # Validasi ketersediaan kredensial Groq sebelum melakukan instansiasi (fail-fast).
        if not settings.groq_api_key:
            raise RuntimeError(
                "Provider 'groq' dipilih tetapi GROQ_API_KEY belum di-set."
            )
        return ChatGroq(
            model=model,
            api_key=settings.groq_api_key,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_output_tokens,
        )
        
    # Menangani kondisi luar batas (edge-case) jika string nama provider tidak dikenali oleh sistem.
    raise RuntimeError(f"Provider LLM tidak didukung: {provider}")