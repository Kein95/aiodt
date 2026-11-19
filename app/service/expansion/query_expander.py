"""Async query expansion — thin wrapper over the text LLM chain.

``expand`` (Vietnamese paraphrase) still uses ``LlmFactory.text_for_expansion``
(the configured text chain). The vi→en bridge ``expand_query_english`` uses ONLY
9router (owner 31/08: DeepSeek mistranslates — banned from translation); missing
key or outage degrades loudly to ``[query]``. Any failure degrades gracefully so
the retrieval path never crashes on expansion.
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from app.core.logger import get_logger
from app.core.settings import Settings
from app.factory.llm_factory import LlmFactory

log = get_logger(__name__)

# VN->EN translation is a PURE function of (query, n) but costs one LLM round-trip
# per search. Measured 20/07: the engine burned 103 min wall-clock for 475 s CPU on
# a 100-query eval — 92% of it blocked on that call, not on retrieval. Setting
# QUERY_EN_CACHE=<path> makes repeat runs replay from disk so an eval sweep measures
# the pipeline instead of the translation API. Off by default: live queries are
# rarely repeated, so a prod cache would only grow.
_EN_CACHE_PATH = os.environ.get("QUERY_EN_CACHE")
_en_cache: dict[str, list[str]] | None = None

# Attempts at the VN->EN bridge before the dense channel is left with raw Vietnamese. Small on
# purpose: the bridge is on the interactive path, and a query the API refuses three times in a
# row is not a blip worth stalling a search over.
_EN_BRIDGE_TRIES = 3
# 03/09: 0.4s khiến cả 3 lượt retry rơi gọn vào cửa sổ ~1-2s — đo trên production, lúc relay
# sau tunnel vừa tỉnh dậy thì E2-E4 của một câu TRAKE 4 sự kiện fail cả 3 lượt (chỉ E1 kịp
# qua) dù relay sống lại chỉ vài giây sau. Giãn thành 2s (cửa sổ thử ~6s) đổi lấy vài giây
# chờ CHỈ khi đang fail; lượt lành ngủ 0s như cũ.
_EN_BRIDGE_BACKOFF_S = 2.0


def _en_cached(key: str) -> list[str] | None:
    """Cached EN variants for ``key``, or None. Loads the file once, lazily."""
    global _en_cache
    if not _EN_CACHE_PATH:
        return None
    if _en_cache is None:
        p = Path(_EN_CACHE_PATH)
        try:
            _en_cache = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
        except (OSError, ValueError) as exc:  # corrupt/unreadable -> start empty, don't crash search
            log.warning("en_cache_load_failed", error=str(exc))
            _en_cache = {}
    return _en_cache.get(key)


def _en_store(key: str, variants: list[str]) -> None:
    """Persist ``variants`` under ``key``. Best-effort: a failed write never fails a search."""
    if not _EN_CACHE_PATH or _en_cache is None:
        return
    _en_cache[key] = variants
    try:
        Path(_EN_CACHE_PATH).write_text(json.dumps(_en_cache, ensure_ascii=False), encoding="utf-8")
    except OSError as exc:
        log.warning("en_cache_write_failed", error=str(exc))


def _dedupe_keep_order(items: list[str]) -> list[str]:
    """Drop empties and duplicates, preserving first-seen order."""
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        text = (item or "").strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


async def expand_query(settings: Settings, query: str, max_variants: int = 3) -> list[str]:
    """Expand ``query`` into [original, ...up to max_variants unique variants].

    On ANY exception (incl. missing API key) logs a warning and returns
    ``[query]``. The original query is always first; the result is capped at
    ``1 + max_variants`` entries.
    """
    original = (query or "").strip()
    variants: list[str] = []
    try:
        variants = await LlmFactory(settings).text_for_expansion().expand_query(query)
    except Exception as exc:  # noqa: BLE001 — degrade gracefully on any failure
        log.warning("query_expansion_failed", error=str(exc))
        return [original] if original else []

    merged = _dedupe_keep_order([original, *variants])
    cap = 1 + max(0, max_variants)
    return merged[:cap]


async def expand_keywords_vn(settings: Settings, query: str) -> list[str]:
    """Vietnamese/on-screen surface forms for the LEXICAL channel. [] on any failure.

    Counterpart to ``expand_query_english``: that one leaves Vietnamese so the visual encoder
    can work, this one mines world knowledge for the Vietnamese strings the OCR/ASR indices
    actually contain (see ``TextLLM.expand_query_keywords_vn``).

    Degrading to [] is safe here in a way it is NOT for the EN bridge: an empty keyword list
    simply means the extra lexical ranker does not run, and the ordinary BM25 channel still
    searches the raw query. So this logs a warning, not an error, and does not retry — the
    caller is already holding a working search.

    Shares the ``QUERY_EN_CACHE`` file with the EN bridge under a distinct key prefix, so one
    eval sweep replays both from disk instead of re-billing the provider per run.
    """
    original = (query or "").strip()
    if not original:
        return []
    key = "kw\t%s" % original
    hit = _en_cached(key)
    if hit is not None:
        return hit
    try:
        # Pinned model, not the shared expansion chain — naming an event from a description is
        # a capability the chain's primary simply lacks (see `kw_expansion_model`).
        factory = LlmFactory(settings)
        client = (
            factory.text_pinned(settings.kw_expansion_model)
            if settings.kw_expansion_model
            else factory.text_for_expansion()
        )
        words = await client.expand_query_keywords_vn(original)
    except Exception as exc:  # noqa: BLE001 — degrade to no extra ranker, never fail a search
        log.warning("keyword_expansion_vn_failed", error=str(exc), query=original[:120])
        return []
    out = _dedupe_keep_order(words)
    if out:
        _en_store(key, out)
    return out


async def expand_query_english(settings: Settings, query: str, n: int) -> list[str]:
    """Expand a (Vietnamese) query into up to ``n`` concise English visual
    queries for the English-centric visual encoder (RAG-fusion broadening).

    Retries before giving up, because giving up is expensive and invisible: the degrade path
    feeds raw Vietnamese to an English-centric encoder, which costs >50% recall on that query
    (measured 20/07) while the search still returns a full 100 rows and still looks healthy. One
    transient 429 therefore drops one query's score with nothing in the result to show it. The
    provider chain already tries each tier once, so a raised error means every tier failed at
    that instant — a short pause and another pass is the cheapest thing that helps.

    Never raises: after the last attempt it still degrades to ``[query]``, but loudly.
    """
    original = (query or "").strip()
    if not original or n <= 0:
        return [original] if original else []

    lines = [ln.strip() for ln in original.splitlines() if ln.strip()]
    if len(lines) > 1:
        # The underlying prompt is written for ONE visual moment: fed a multi-line block
        # (e.g. "E1: ...\nE2: ..."), it silently translates only the FIRST line and drops
        # the rest — no error, no warning. TRAKE avoids this entirely by pre-splitting into
        # events and pinning each one's translation before this function ever sees more than
        # one line (see event_decomposer._marker_split, trake_events_en.json). This endpoint
        # has no such pre-split, so translate each line on its own and concatenate, the same
        # way TRAKE does it, instead of ever sending the raw multi-line block in one call.
        translated: list[str] = []
        for line in lines:
            translated.extend(await expand_query_english(settings, line, 1))
        return _dedupe_keep_order(translated)

    key = "%d\t%s" % (n, original)
    hit = _en_cached(key)
    if hit is not None:
        return hit

    last_err: str | None = None
    # 9router là ĐỊA CHỈ DUY NHẤT dịch vi→en (owner 31/08: DeepSeek dịch sai — "riềng tía"
    # → giữ tiếng Việt; bị loại khỏi mảng dịch, KHÔNG dùng làm fallback). Thiếu key/tắt
    # flag/9router chết → retry rồi degrade [query] về tiếng Việt (đắt: CLIP mất >50% recall
    # câu đó) nhưng đúng chủ ý: thà degrade ồn ào còn hơn lặng lẽ dịch sai.
    if not (settings.nine_router_translate_primary and settings.nine_router_key):
        log.error(
            "query_expansion_en_no_translator",
            error="9ROUTER_KEY thieu hoac nine_router_translate_primary=False — khong con dich vi→en (DeepSeek da loai khoi mảng dịch)",
            query=original[:120],
        )
        return [original]
    for attempt in range(1, _EN_BRIDGE_TRIES + 1):
        try:
            client = LlmFactory(settings).text_9router_dich()
            variants = await client.expand_query_english(
                original, n
            )
        except Exception as exc:  # noqa: BLE001 — retry, then degrade; never crash a search
            last_err, variants = str(exc), []
        else:
            # An empty list is a malformed reply, not a translation, and it degrades exactly
            # like a network error — so it earns a retry too.
            last_err = None if variants else "empty reply"
        merged = _dedupe_keep_order(variants)
        if merged:
            out = merged[:n]
            # Only a real translation is cached; the [original] degrade path is NOT — caching a
            # failure would freeze an API outage into every later run of the same query.
            _en_store(key, out)
            return out
        if attempt < _EN_BRIDGE_TRIES:
            await asyncio.sleep(_EN_BRIDGE_BACKOFF_S * attempt)

    log.error(
        "query_expansion_en_degraded_to_vietnamese",
        error=last_err,
        tries=_EN_BRIDGE_TRIES,
        query=original[:120],
    )
    return [original]
