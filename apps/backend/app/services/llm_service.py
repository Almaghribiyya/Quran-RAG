"""
Why: File ini menjadi jembatan utama untuk berinteraksi dengan penyedia Large Language Model (seperti Gemini, Groq, dll).
Kegunaan & Manfaat: Mengelola state LLM clients, fallback mekanisme antar provider, serta logic retry eksponensial. Memastikan layanan LLM tetap tangguh dan merespons pertanyaan tanpa putus dengan menjaga limit concurrency.

Referensi & Dependensi:
- Langchain Core: https://python.langchain.com/docs/core_concepts/
- Exponential Backoff: https://en.wikipedia.org/wiki/Exponential_backoff
"""

import asyncio
import logging
from collections.abc import AsyncGenerator

from app.config import Settings
from app.services.llm_clients import build_llm_client
from app.services.llm_prompts import (
    FALLBACK_MESSAGE,
    FOLLOWUP_REWRITE_PROMPT,
    QUERY_REFINEMENT_PROMPT,
    STYLE_REWRITE_PROMPT,
)
from app.services.llm_resilience import (
    ProviderGuard,
    classify_llm_error,
    is_retryable_reason,
    retry_delay_seconds,
)
from app.services.llm_text import clean_refined_query, clean_style_output, format_prompt

logger = logging.getLogger(__name__)


class LLMService:
    def __init__(self, settings: Settings) -> None:
        """
        Inisialisasi klien LLM primary dan fallback beserta guard perlindungan API rate limit.
        Tujuan: Membangun dependensi wrapper LLM yang tahan banting (resilient) untuk digunakan di layer service RAG.
        """
        self._settings = settings
        self._followup_rewrite_max_chars = max(800, settings.rag_followup_rewrite_max_chars)
        self._retry_max_attempts = max(1, settings.llm_retry_max_attempts)
        self._retry_base_delay_s = max(0.05, settings.llm_retry_base_delay_ms / 1000.0)
        self._retry_max_delay_s = max(
            self._retry_base_delay_s,
            settings.llm_retry_max_delay_ms / 1000.0,
        )
        self._retry_jitter_s = max(0.0, settings.llm_retry_jitter_ms / 1000.0)
        self._primary_provider = (settings.llm_provider or "openai").strip().lower()
        self._fallback_provider = (
            (settings.llm_fallback_provider or "").strip().lower()
            or self._primary_provider
        )
        self._primary = build_llm_client(
            settings=settings,
            provider=self._primary_provider,
            model=settings.llm_primary_model,
        )
        self._fallback = build_llm_client(
            settings=settings,
            provider=self._fallback_provider,
            model=settings.llm_fallback_model,
        )
        shared_guard = ProviderGuard(
            rpm=settings.llm_provider_chat_rpm,
            burst=settings.llm_provider_chat_burst,
            max_concurrency=settings.llm_provider_chat_max_concurrency,
        )
        self._provider_guards = {
            self._primary_provider: shared_guard,
            self._fallback_provider: shared_guard
            if self._fallback_provider == self._primary_provider
            else ProviderGuard(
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

    async def _sleep_retry(self, attempt_index: int) -> None:
        """
        Menunda eksekusi secara asinkron dengan kalkulasi jeda waktu berjenjang (exponential backoff).
        Tujuan: Memberi waktu sistem provider memulihkan kapasitas (menghindari 429) sebelum request berikutnya diluncurkan.
        """
        await asyncio.sleep(
            retry_delay_seconds(
                attempt_index=attempt_index,
                base_delay_s=self._retry_base_delay_s,
                max_delay_s=self._retry_max_delay_s,
                jitter_s=self._retry_jitter_s,
            )
        )

    async def _invoke_with_retry(
        self,
        *,
        stage: str,
        provider_name: str,
        client,
        prompt_text: str,
    ):
        """
        Memanggil API LLM dengan mekanisme perlindungan (guard) dan mencoba ulang (retry).
        Tujuan: Memastikan tidak ada request yang gagal hanya karena transient error ringan.
        """
        guard = self._provider_guards[provider_name]
        for attempt in range(self._retry_max_attempts):
            try:
                async with guard.slot():
                    return await client.ainvoke(prompt_text)
            except Exception as error:
                reason = classify_llm_error(error)
                is_last = attempt >= self._retry_max_attempts - 1
                logger.warning(
                    "LLM_FAIL stage=%s provider=%s reason=%s attempt=%d/%d",
                    stage,
                    provider_name,
                    reason,
                    attempt + 1,
                    self._retry_max_attempts,
                )
                if is_last or not is_retryable_reason(reason):
                    break
                await self._sleep_retry(attempt)
        return None

    async def _invoke_with_fallback(self, stage: str, prompt_text: str):
        """
        Melakukan pemanggilan LLM. Jika primary gagal, dialihkan (graceful degrade) ke fallback provider.
        Tujuan: Menjamin high-availability pada proses inferensi LLM sehingga user jarang menemui downtime.
        """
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
        """
        Memperbaiki pertanyaan user yang ambigu menjadi query pencarian (search string) yang optimal.
        Tujuan: Meningkatkan relevansi pencarian semantik (Vector DB) dengan menangkap keyword yang tepat.
        """
        prompt_text = QUERY_REFINEMENT_PROMPT.format(
            query=query,
            context_hint=context_hint or "-",
        )
        response = await self._invoke_with_fallback("refine_query", prompt_text)
        return clean_refined_query(response.content) if response else ""

    async def rewrite_followup_query(
        self,
        query: str,
        conversation_history: str = "",
        max_history_chars: int | None = None,
    ) -> str:
        """
        Menyambungkan konteks dari chat sebelumnya ke pertanyaan baru (follow up).
        Tujuan: Menjadikan query lanjutan menjadi query mandiri (standalone) yang mudah dicari di Vector DB.
        """
        if not query.strip():
            return ""
        if not conversation_history.strip():
            return clean_refined_query(query)

        budget = max_history_chars if max_history_chars and max_history_chars > 0 else self._followup_rewrite_max_chars
        prompt_text = FOLLOWUP_REWRITE_PROMPT.format(
            query=query,
            conversation_history=conversation_history[:budget],
        )
        response = await self._invoke_with_fallback("rewrite_followup", prompt_text)
        rewritten = clean_refined_query(response.content) if response else ""
        return rewritten or clean_refined_query(query)

    async def generate(
        self,
        konteks: str,
        pertanyaan: str,
        riwayat: str = "",
        is_first_turn: bool = True,
        answer_mode: str = "tematik",
    ) -> str:
        """
        Meminta LLM untuk menghasilkan jawaban utuh (sekaligus) berdasarkan konteks referensi dan riwayat chat.
        Tujuan: Digunakan oleh sistem (atau fallback) jika streaming dinonaktifkan/gagal.
        """
        prompt_text = format_prompt(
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
        """
        Mengubah gaya bahasa dan tata bahasa dari jawaban faktual agar lebih natural/konvensional, tanpa mengubah makna (anti-hallucination guard).
        Tujuan: Memberikan sentuhan personal dan persona ramah kepada output kaku mesin LLM.
        """
        if not core_answer.strip():
            return ""
        prompt_text = STYLE_REWRITE_PROMPT.format(
            pertanyaan=pertanyaan,
            answer_mode=answer_mode,
            core_answer=core_answer,
            allowed_references=allowed_references or "-",
        )
        response = await self._invoke_with_fallback("style_rewrite", prompt_text)
        rewritten = clean_style_output(response.content) if response else ""
        return rewritten or core_answer

    async def _stream_from_provider(
        self,
        *,
        provider_name: str,
        client,
        prompt_text: str,
    ) -> AsyncGenerator[str, None]:
        """
        Membaca token LLM sedikit demi sedikit saat diproduksi.
        Tujuan: Digunakan sebagai generator internal untuk proses streaming utama.
        """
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
                reason = classify_llm_error(error)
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
                if is_last or not is_retryable_reason(reason):
                    return
                await self._sleep_retry(attempt)

    async def stream(
        self,
        konteks: str,
        pertanyaan: str,
        riwayat: str = "",
        is_first_turn: bool = True,
        answer_mode: str = "tematik",
    ) -> AsyncGenerator[str, None]:
        """
        Memproduksi teks jawaban final secara real-time ke client.
        Tujuan: Memberikan UX yang lebih responsif karena pengguna tidak perlu menunggu teks lengkap dihasilkan sebelum mulai membaca.
        """
        prompt_text = format_prompt(
            konteks,
            pertanyaan,
            riwayat,
            is_first_turn=is_first_turn,
            answer_mode=answer_mode,
        )

        emitted = False
        async for part in self._stream_from_provider(
            provider_name=self._primary_provider,
            client=self._primary,
            prompt_text=prompt_text,
        ):
            emitted = True
            yield part
        if emitted:
            return

        async for part in self._stream_from_provider(
            provider_name=self._fallback_provider,
            client=self._fallback,
            prompt_text=prompt_text,
        ):
            emitted = True
            yield part
        if not emitted:
            yield FALLBACK_MESSAGE
