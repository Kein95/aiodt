"""Retry helpers (tenacity wrappers) for transient API calls.

Phase 0: stub. Phase 1/4 will use these for the LLM relay calls.
"""
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

DEFAULT_RETRY = retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True,
)


def llm_retry(exc_types: tuple = (Exception,)):
    """Standard retry decorator for LLM API calls.

    Usage:
        @llm_retry()
        async def call_deepseek(...): ...
    """
    return retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type(exc_types),
        reraise=True,
    )
