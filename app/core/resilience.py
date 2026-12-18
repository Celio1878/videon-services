"""Resilience primitives: ProviderError, CircuitBreaker, and bounded retries."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from typing import TypeVar

from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

T = TypeVar("T")


class ProviderError(RuntimeError):
    """Raised when a local AI or media provider is unavailable or returns invalid output."""


class CircuitBreaker:
    """Simple consecutive-failure circuit breaker."""

    def __init__(self, failure_threshold: int = 3, recovery_seconds: float = 30.0) -> None:
        self._threshold = failure_threshold
        self._recovery_seconds = recovery_seconds
        self._failures = 0
        self._opened_at: float | None = None

    @property
    def is_open(self) -> bool:
        if self._opened_at is None:
            return False
        if (time.monotonic() - self._opened_at) >= self._recovery_seconds:
            self._opened_at = None
            self._failures = 0
            return False
        return True

    def record_success(self) -> None:
        self._failures = 0
        self._opened_at = None

    def record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self._threshold:
            self._opened_at = time.monotonic()

    async def call(self, fn: Callable[[], Awaitable[T]]) -> T:
        if self.is_open:
            raise ProviderError("Circuit breaker open for local provider")
        try:
            result = await fn()
            self.record_success()
            return result
        except Exception as exc:
            self.record_failure()
            if isinstance(exc, ProviderError):
                raise
            raise ProviderError(str(exc)) from exc


async def retry_provider_call[R](fn: Callable[[], Awaitable[R]]) -> R:
    """Retry transient ProviderError calls up to 3 times with short exponential backoff."""

    @retry(
        retry=retry_if_exception_type(ProviderError),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.1, min=0.1, max=1.0),
        reraise=True,
    )
    async def _wrapped() -> R:
        return await fn()

    return await _wrapped()
