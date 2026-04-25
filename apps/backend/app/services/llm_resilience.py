import asyncio
import random
import time
from contextlib import asynccontextmanager


def is_retryable_reason(reason: str) -> bool:
    return reason in {"rate_limit_or_quota", "timeout", "network"}


def classify_llm_error(error: Exception) -> str:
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


def retry_delay_seconds(
    attempt_index: int,
    base_delay_s: float,
    max_delay_s: float,
    jitter_s: float,
) -> float:
    backoff = min(
        max_delay_s,
        base_delay_s * (2 ** max(0, attempt_index)),
    )
    jitter = random.uniform(0.0, jitter_s) if jitter_s > 0 else 0.0
    return backoff + jitter


class AsyncTokenBucket:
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


class ProviderGuard:
    def __init__(self, *, rpm: int, burst: int, max_concurrency: int) -> None:
        self._bucket = AsyncTokenBucket(rpm=rpm, burst=burst)
        self._semaphore = asyncio.Semaphore(max(1, int(max_concurrency)))

    @asynccontextmanager
    async def slot(self):
        await self._bucket.acquire()
        async with self._semaphore:
            yield
