"""Async wrapper over the text-LLM-chain object extraction with an in-process cache.

Maps Vietnamese queries -> Open Images V4 entity names (Capitalized EN) so the
object lexical index can be filtered. Caches results to avoid re-hitting the
LLM for repeated queries within a process lifetime.

Public API
----------
- ``extract_objects(settings, query)``      — full text() chain (accurate, slower)
- ``extract_objects_fast(settings, query)`` — text_for_expansion() chain (fast model)
  Used by the /kis/objects chip endpoint where latency matters more than accuracy.
"""
from __future__ import annotations

from app.core.logger import get_logger
from app.core.settings import Settings
from app.factory.llm_factory import LlmFactory

log = get_logger(__name__)

# In-process caches: query -> extracted entities. Bounded by _CACHE_CAP; oldest
# insertion is evicted first (dict preserves insertion order in 3.7+).
_CACHE: dict[str, list[str]] = {}
_CACHE_FAST: dict[str, list[str]] = {}
_CACHE_CAP = 1000


def _insert_cache(cache: dict[str, list[str]], query: str, result: list[str]) -> None:
    """Evict oldest entry when over capacity, then insert."""
    if len(cache) >= _CACHE_CAP:
        oldest = next(iter(cache))
        cache.pop(oldest, None)
    cache[query] = result


async def extract_objects(settings: Settings, query: str) -> list[str]:
    """Extract OIV4 Capitalized-EN entities from a query, with caching.

    Uses the full text() chain (see ``text_chain`` for the live tiers).
    Returns a list of entity names; never raises on LLM failure (logs a
    warning and returns []). Results are cached per query string.
    """
    if query in _CACHE:
        return _CACHE[query]

    try:
        result = await LlmFactory(settings).text().extract_objects(query)
        if not isinstance(result, list):
            result = []
    except Exception as exc:  # noqa: BLE001 — graceful degradation; never crash request path
        log.warning("object_extract_failed", error=str(exc))
        result = []

    _insert_cache(_CACHE, query, result)
    return result


async def extract_objects_fast(settings: Settings, query: str) -> list[str]:
    """Extract OIV4 entities using the fast expansion model (lower latency).

    Uses ``LlmFactory.text_for_expansion()`` which pins the single fast model
    (e.g. deepseek-chat) when ``settings.expansion_model`` is set, rather than
    the full 3-tier chain. ``text_for_expansion()`` exposes ``extract_objects``
    because ``OpenAICompatTextClient`` implements the full TextLLM protocol.

    Graceful [] on any failure (no API keys / network / malformed reply).
    Separate cache from ``extract_objects`` so slow/fast results don't collide.
    """
    if query in _CACHE_FAST:
        return _CACHE_FAST[query]

    try:
        # text_for_expansion() → OpenAICompatTextClient which has extract_objects
        client = LlmFactory(settings).text_for_expansion()
        result = await client.extract_objects(query)
        if not isinstance(result, list):
            result = []
    except Exception as exc:  # noqa: BLE001 — graceful degradation
        log.warning("object_extract_fast_failed", error=str(exc))
        result = []

    _insert_cache(_CACHE_FAST, query, result)
    return result
