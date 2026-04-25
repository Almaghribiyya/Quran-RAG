from langchain_google_genai import ChatGoogleGenerativeAI

try:
    from langchain_groq import ChatGroq
except Exception:
    ChatGroq = None

from app.config import Settings


def build_llm_client(settings: Settings, provider: str, model: str):
    if provider == "gemini":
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
        if ChatGroq is None:
            raise RuntimeError(
                "Provider 'groq' dipilih tetapi paket langchain-groq belum terpasang."
            )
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
    raise RuntimeError(f"Provider LLM tidak didukung: {provider}")
