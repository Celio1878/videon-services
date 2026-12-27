"""Resilience primitives: ProviderError, functional circuit breaker, and bounded retries."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential


class ProviderError(RuntimeError):
    """Raised when a local AI or media provider is unavailable or returns invalid output."""


@dataclass(frozen=True)
class CircuitBreakerHandle:
    """Zero-method handle exposing closure-backed circuit breaker functions."""

    is_open: Callable[[], bool]
    record_success: Callable[[], None]
    record_failure: Callable[[], None]
    call: Callable[[Callable[[], Awaitable[Any]]], Awaitable[Any]]


def create_circuit_breaker(
    failure_threshold: int = 3,
    recovery_seconds: float = 30.0,
) -> CircuitBreakerHandle:
    """Create a simple consecutive-failure circuit breaker backed by closure state."""
    failures = 0
    opened_at: float | None = None

    def is_open() -> bool:
        nonlocal failures, opened_at
        if opened_at is None:
            return False
        if (time.monotonic() - opened_at) >= recovery_seconds:
            opened_at = None
            failures = 0
            return False
        return True

    def record_success() -> None:
        nonlocal failures, opened_at
        failures = 0
        opened_at = None

    def record_failure() -> None:
        nonlocal failures, opened_at
        failures += 1
        if failures >= failure_threshold:
            opened_at = time.monotonic()

    async def call(fn: Callable[[], Awaitable[Any]]) -> Any:
        if is_open():
            raise ProviderError("Circuit breaker open for local provider")
        try:
            result = await fn()
            record_success()
            return result
        except Exception as exc:
            record_failure()
            if isinstance(exc, ProviderError):
                raise
            raise ProviderError(str(exc)) from exc

    return CircuitBreakerHandle(
        is_open=is_open,
        record_success=record_success,
        record_failure=record_failure,
        call=call,
    )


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
