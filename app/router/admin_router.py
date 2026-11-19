"""Admin maintenance endpoints — gated (see app/main.py `gated` group).

Currently one endpoint: clear the in-process caches that can go stale between
data-refresh runs (object-extraction LLM cache, boilerplate spread map). Does
NOT touch the paid VN->EN translation cache, settings cache, or auth cache —
see the docstring on the handler for why.
"""
from __future__ import annotations

from fastapi import APIRouter

from app.service.expansion import object_extractor
from app.service.search.boilerplate_filter import _load_spread_map

router = APIRouter(prefix="/admin", tags=["admin"])


@router.post("/cache/clear")
async def clear_cache() -> dict:
    """Clear in-process caches safe to drop: object-extraction results and the
    boilerplate spread map (lru_cache — next read reloads it from disk).

    Deliberately excludes: query_expander's VN->EN cache (paid API calls,
    persisted to disk), settings get_settings cache (mid-request .env reload
    risk), and auth's user cache (unrelated to "clear cache" intent).
    """
    n_object_extractor = len(object_extractor._CACHE)
    n_object_extractor_fast = len(object_extractor._CACHE_FAST)
    n_boilerplate = _load_spread_map.cache_info().currsize

    object_extractor._CACHE.clear()
    object_extractor._CACHE_FAST.clear()
    _load_spread_map.cache_clear()

    return {
        "cleared": {
            "object_extractor": n_object_extractor,
            "object_extractor_fast": n_object_extractor_fast,
            "boilerplate_spread_map": n_boilerplate,
        }
    }
