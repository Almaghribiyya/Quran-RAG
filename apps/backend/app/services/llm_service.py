import logging
import re
import asyncio
import random
import time
from contextlib import asynccontextmanager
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
    STYLE_REWRITE_PROMPT,
)

logger = logging.getLogger(__name__)


def _is_retryable_reason(reason: str) -> bool:
    return reason in {"rate_limit_or_quota", "timeout", "network"}


class _AsyncTokenBucket:
    def __init__(self, *, rpm: int, burst: int) -> None:
        self._rpm = max(0, int(rpm))
        self._burst = max(1, int(burst))
        self._tokens = float(self._burst)
        self._last = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        if self._rpm <= 0:
            return
        refill_per_second = float(self._rpm) / 60.0
        while True:
            async with self._lock:
                now = time.monotonic()
                elapsed = max(0.0, now - self._last)
                self._tokens = min(
                    float(self._burst),
                    self._tokens + (elapsed * refill_per_second),
                )
                self._last = now
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return
                need = (1.0 - self._tokens) / max(refill_per_second, 1e-6)
            await asyncio.sleep(min(max(need, 0.02), 1.2))


class _ProviderGuard:
    def __init__(self, *, rpm: int, burst: int, max_concurrency: int) -> None:
        self._bucket = _AsyncTokenBucket(rpm=rpm, burst=burst)
        self._semaphore = asyncio.Semaphore(max(1, int(max_concurrency)))

    @asynccontextmanager
    async def slot(self):
        await self._bucket.acquire()
        async with self._semaphore:
            yield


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


def _clean_style_output(text: str) -> str:
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n").strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned


class LLMService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._followup_rewrite_max_chars = max(800, settings.rag_followup_rewrite_max_chars)
        self._retry_max_attempts = max(1, settings.llm_retry_max_attempts)
        self._retry_base_delay_s = max(0.05, settings.llm_retry_base_delay_ms / 1000.0)
        self._retry_max_delay_s = max(
            self._retry_base_delay_s,
            settings.llm_retry_max_delay_ms / 1000.0,
        )
        self._retry_jitter_s = max(0.0, settings.llm_retry_jitter_ms / 1000.0)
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
        shared_guard = _ProviderGuard(
            rpm=settings.llm_provider_chat_rpm,
            burst=settings.llm_provider_chat_burst,
            max_concurrency=settings.llm_provider_chat_max_concurrency,
        )
        self._provider_guards = {
            self._primary_provider: shared_guard,
            self._fallback_provider: shared_guard
            if self._fallback_provider == self._primary_provider
            else _ProviderGuard(
                rpm=settings.llm_provider_chat_rpm,
                burst=settings.llm_provider_chat_burst,
                max_concurrency=settings.llm_provider_chat_max_concurrency,
            ),
        }
        logger.info(
            "LLM initialized: primary=%s/%s fallback=%s/%s retry=%d rpm=%d burst=%d concurrency=%d",
            self._primary_provider,
            settings.llm_primary_model,
            self._fallback_provider,
            settings.llm_fallback_model,
            self._retry_max_attempts,
            settings.llm_provider_chat_rpm,
            settings.llm_provider_chat_burst,
            settings.llm_provider_chat_max_concurrency,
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

    async def _sleep_retry(self, attempt_index: int) -> None:
        backoff = min(
            self._retry_max_delay_s,
            self._retry_base_delay_s * (2 ** max(0, attempt_index)),
        )
        jitter = random.uniform(0.0, self._retry_jitter_s) if self._retry_jitter_s > 0 else 0.0
        await asyncio.sleep(backoff + jitter)

    async def _invoke_with_retry(
        self,
        *,
        stage: str,
        provider_name: str,
        client,
        prompt_text: str,
    ):
        guard = self._provider_guards[provider_name]
        for attempt in range(self._retry_max_attempts):
            try:
                async with guard.slot():
                    return await client.ainvoke(prompt_text)
            except Exception as error:
                reason = _classify_llm_error(error)
                is_last = attempt >= self._retry_max_attempts - 1
                logger.warning(
                    "LLM_FAIL stage=%s provider=%s reason=%s attempt=%d/%d",
                    stage,
                    provider_name,
                    reason,
                    attempt + 1,
                    self._retry_max_attempts,
                )
                if is_last or not _is_retryable_reason(reason):
                    break
                await self._sleep_retry(attempt)
        return None

    async def _invoke_with_fallback(self, stage: str, prompt_text: str):
        primary_response = await self._invoke_with_retry(
            stage=stage,
            provider_name=self._primary_provider,
            client=self._primary,
            prompt_text=prompt_text,
        )
        if primary_response is not None:
            return primary_response

        fallback_response = await self._invoke_with_retry(
            stage=stage,
            provider_name=self._fallback_provider,
            client=self._fallback,
            prompt_text=prompt_text,
        )
        if fallback_response is None:
            logger.error(
                "LLM_FAIL stage=%s final_status=all_provider_failed",
                stage,
            )
        return fallback_response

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

    async def rewrite_answer_style(
        self,
        pertanyaan: str,
        answer_mode: str,
        core_answer: str,
        allowed_references: str = "",
    ) -> str:
        if not core_answer.strip():
            return ""
        prompt_text = STYLE_REWRITE_PROMPT.format(
            pertanyaan=pertanyaan,
            answer_mode=answer_mode,
            core_answer=core_answer,
            allowed_references=allowed_references or "-",
        )
        response = await self._invoke_with_fallback("style_rewrite", prompt_text)
        rewritten = _clean_style_output(response.content) if response else ""
        return rewritten or core_answer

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
        async def _stream_from_provider(client, provider_name: str):
            guard = self._provider_guards[provider_name]
            for attempt in range(self._retry_max_attempts):
                yielded_any = False
                try:
                    async with guard.slot():
                        async for chunk in client.astream(prompt_text):
                            if chunk.content:
                                yielded_any = True
                                yield chunk.content
                    return
                except Exception as error:
                    reason = _classify_llm_error(error)
                    is_last = attempt >= self._retry_max_attempts - 1
                    if yielded_any:
                        logger.error(
                            "LLM_STREAM_FAIL provider=%s mid_stream reason=%s",
                            provider_name,
                            reason,
                        )
                        return
                    logger.warning(
                        "LLM_STREAM_FAIL provider=%s reason=%s attempt=%d/%d",
                        provider_name,
                        reason,
                        attempt + 1,
                        self._retry_max_attempts,
                    )
                    if is_last or not _is_retryable_reason(reason):
                        return
                    await self._sleep_retry(attempt)

        emitted = False
        async for part in _stream_from_provider(self._primary, self._primary_provider):
            emitted = True
            yield part
        if emitted:
            return

        async for part in _stream_from_provider(self._fallback, self._fallback_provider):
            emitted = True
            yield part
        if not emitted:
            yield FALLBACK_MESSAGE
