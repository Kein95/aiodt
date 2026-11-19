"""Retry decorator + circuit breaker for extraction workers.

Wraps tenacity for consistent exponential-backoff-with-jitter behavior.
Per Workflow #3 finding: fail-loud > silent fallback — retries only mask
transient errors (network, rate limit), not data/schema bugs.
"""
from __future__ import annotations

import time
from contextlib import AbstractContextManager
from typing import Callable, TypeVar

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

T = TypeVar("T")


def with_retry(
    max_attempts: int = 3,
    backoff_seconds: float = 2.0,
    exc_types: tuple = (Exception,),
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Decorate a callable with exponential backoff + jitter.

    Args:
        max_attempts: Total tries (initial + retries).
        backoff_seconds: Base wait between attempts; jittered exponential.
        exc_types: Exception types that trigger retry. Anything else raises immediately.
    """
    def decorator(fn: Callable[..., T]) -> Callable[..., T]:
        return retry(
            stop=stop_after_attempt(max_attempts),
            wait=wait_exponential_jitter(initial=backoff_seconds, max=backoff_seconds * 8),
            retry=retry_if_exception_type(exc_types),
            reraise=True,
        )(fn)
    return decorator


class CircuitBreakerOpen(RuntimeError):
    """Raised when entering a tripped circuit breaker."""


class CircuitBreaker(AbstractContextManager):
    """Simple in-process circuit breaker.

    Opens after `failure_threshold` consecutive failures; refuses entry
    until `reset_after` seconds have elapsed since the trip.
    """

    def __init__(self, failure_threshold: int = 5, reset_after: float = 60.0) -> None:
        self.failure_threshold = failure_threshold
        self.reset_after = reset_after
        self._failures = 0
        self._opened_at: float | None = None

    def __enter__(self) -> "CircuitBreaker":
        if self._opened_at is not None:
            elapsed = time.monotonic() - self._opened_at
            if elapsed < self.reset_after:
                raise CircuitBreakerOpen(
                    f"Circuit open ({self._failures} failures); retry in {self.reset_after - elapsed:.1f}s"
                )
            # Half-open: allow a probe attempt.
            self._opened_at = None
            self._failures = 0
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is None:
            self._failures = 0
            return False
        self._failures += 1
        if self._failures >= self.failure_threshold:
            self._opened_at = time.monotonic()
        return False
