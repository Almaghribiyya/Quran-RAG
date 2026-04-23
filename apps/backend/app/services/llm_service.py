import logging
import re
from collections.abc import AsyncGenerator

from langchain_google_genai import ChatGoogleGenerativeAI

try:
    from langchain_groq import ChatGroq
except Exception:
    ChatGroq = None

from app.config import Settings
from app.services.llm_prompts import (
    FALLBACK_MESSAGE,
    FOLLOWUP_REWRITE_PROMPT,
    QURAN_QA_PROMPT,
    QURAN_QA_PROMPT_WITH_HISTORY,
    QUERY_REFINEMENT_PROMPT,
)

logger = logging.getLogger(__name__)


def _classify_llm_error(error: Exception) -> str:
    message = str(error).lower()
    if any(token in message for token in ["rate", "quota", "resource_exhausted", "429"]):
        return "rate_limit_or_quota"
    if any(token in message for token in ["timeout", "timed out", "deadline"]):
        return "timeout"
    if any(token in message for token in ["auth", "unauthorized", "forbidden", "permission", "apikey", "api key", "401", "403"]):
        return "authentication_or_permission"
    if any(token in message for token in ["connection", "network", "dns", "socket", "unreachable"]):
        return "network"
    return "unknown"


def _format_prompt(
    konteks: str,
    pertanyaan: str,
    riwayat: str = "",
    is_first_turn: bool = True,
    answer_mode: str = "tematik",
) -> str:
    if riwayat:
        return QURAN_QA_PROMPT_WITH_HISTORY.format(
            konteks=konteks,
            pertanyaan=pertanyaan,
            riwayat=riwayat,
            is_first_turn=str(is_first_turn).lower(),
            answer_mode=answer_mode,
        )
    return QURAN_QA_PROMPT.format(
        konteks=konteks,
        pertanyaan=pertanyaan,
        is_first_turn=str(is_first_turn).lower(),
        answer_mode=answer_mode,
    )


def _clean_refined_query(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    cleaned = cleaned.replace("\n", " ").strip()
    cleaned = re.sub(r"^keluaran\s*:\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^query\s*:\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:180]


class LLMService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._followup_rewrite_max_chars = max(800, settings.rag_followup_rewrite_max_chars)
        self._primary_provider = (settings.llm_provider or "gemini").strip().lower()
        self._fallback_provider = (
            (settings.llm_fallback_provider or "").strip().lower()
            or self._primary_provider
        )
        self._primary = self._build_client(
            provider=self._primary_provider,
            model=settings.llm_primary_model,
        )
        self._fallback = self._build_client(
            provider=self._fallback_provider,
            model=settings.llm_fallback_model,
        )
        logger.info(
            "LLM initialized: primary=%s/%s fallback=%s/%s",
            self._primary_provider,
            settings.llm_primary_model,
            self._fallback_provider,
            settings.llm_fallback_model,
        )

    def _build_client(self, provider: str, model: str):
        if provider == "gemini":
            if not self._settings.gemini_api_key:
                raise RuntimeError(
                    "Provider 'gemini' dipilih tetapi GEMINI_API_KEY belum di-set."
                )
            return ChatGoogleGenerativeAI(
                model=model,
                google_api_key=self._settings.gemini_api_key,
                temperature=self._settings.llm_temperature,
                max_output_tokens=self._settings.llm_max_output_tokens,
            )
        if provider == "groq":
            if ChatGroq is None:
                raise RuntimeError(
                    "Provider 'groq' dipilih tetapi paket langchain-groq belum terpasang."
                )
            if not self._settings.groq_api_key:
                raise RuntimeError(
                    "Provider 'groq' dipilih tetapi GROQ_API_KEY belum di-set."
                )
            return ChatGroq(
                model=model,
                api_key=self._settings.groq_api_key,
                temperature=self._settings.llm_temperature,
                max_tokens=self._settings.llm_max_output_tokens,
            )
        raise RuntimeError(f"Provider LLM tidak didukung: {provider}")

    async def _invoke_with_fallback(self, stage: str, prompt_text: str):
        try:
            return await self._primary.ainvoke(prompt_text)
        except Exception as error:
            logger.warning(
                "LLM_FAIL stage=%s provider=%s reason=%s",
                stage,
                self._primary_provider,
                _classify_llm_error(error),
            )
        try:
            return await self._fallback.ainvoke(prompt_text)
        except Exception as error:
            logger.error(
                "LLM_FAIL stage=%s fallback_provider=%s reason=%s",
                stage,
                self._fallback_provider,
                _classify_llm_error(error),
            )
        return None

    async def refine_search_query(self, query: str, context_hint: str = "") -> str:
        prompt_text = QUERY_REFINEMENT_PROMPT.format(
            query=query,
            context_hint=context_hint or "-",
        )
        response = await self._invoke_with_fallback("refine_query", prompt_text)
        return _clean_refined_query(response.content) if response else ""

    async def rewrite_followup_query(
        self,
        query: str,
        conversation_history: str = "",
        max_history_chars: int | None = None,
    ) -> str:
        if not query.strip():
            return ""
        if not conversation_history.strip():
            return _clean_refined_query(query)

        budget = max_history_chars if max_history_chars and max_history_chars > 0 else self._followup_rewrite_max_chars
        prompt_text = FOLLOWUP_REWRITE_PROMPT.format(
            query=query,
            conversation_history=conversation_history[:budget],
        )
        response = await self._invoke_with_fallback("rewrite_followup", prompt_text)
        rewritten = _clean_refined_query(response.content) if response else ""
        return rewritten or _clean_refined_query(query)

    async def generate(
        self,
        konteks: str,
        pertanyaan: str,
        riwayat: str = "",
        is_first_turn: bool = True,
        answer_mode: str = "tematik",
    ) -> str:
        prompt_text = _format_prompt(
            konteks,
            pertanyaan,
            riwayat,
            is_first_turn=is_first_turn,
            answer_mode=answer_mode,
        )
        response = await self._invoke_with_fallback("generate", prompt_text)
        return response.content if response else FALLBACK_MESSAGE

    async def stream(
        self,
        konteks: str,
        pertanyaan: str,
        riwayat: str = "",
        is_first_turn: bool = True,
        answer_mode: str = "tematik",
    ) -> AsyncGenerator[str, None]:
        prompt_text = _format_prompt(
            konteks,
            pertanyaan,
            riwayat,
            is_first_turn=is_first_turn,
            answer_mode=answer_mode,
        )
        yielded_any = False
        try:
            async for chunk in self._primary.astream(prompt_text):
                if chunk.content:
                    yielded_any = True
                    yield chunk.content
            return
        except Exception as error:
            if yielded_any:
                logger.error(
                    "LLM_STREAM_FAIL mid_stream reason=%s",
                    _classify_llm_error(error),
                )
                return
            logger.warning("LLM_FAIL stream reason=%s", _classify_llm_error(error))

        try:
            async for chunk in self._fallback.astream(prompt_text):
                if chunk.content:
                    yield chunk.content
        except Exception as error:
            logger.error(
                "LLM_FAIL stream_fallback reason=%s",
                _classify_llm_error(error),
            )
            yield FALLBACK_MESSAGE
