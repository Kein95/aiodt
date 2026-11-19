"""BM25 lexical search — thin async wrapper over a LexicalSearcher repo.

Picks the transcript / OCR / caption indices, then delegates to
``repo.bm25_search``. There is no per-index boost here: relative channel weight
is decided downstream by the facet prior in ``weighted_rrf``, and that consumes
RANK, not score. A query-time boost would be a second, redundant weighting
mechanism that could only shift which docs enter the candidate pool, since
``split_bm25_by_channel`` re-ranks each channel 0..n before fusion sees it.

Pure orchestration: no store imports here. The repo owns the Elasticsearch
client and tolerates missing indices (asr/ocr/captions may not exist yet),
returning ``[]`` rather than crashing the request path.

Return value
------------
``(hits, snippets)`` where:
- ``hits``     — list[RankerHit] with ``source="bm25"`` (unchanged from v1).
- ``snippets`` — dict mapping ``global_id → {kind: fragment}`` where
  kind is ``"ocr" | "asr" | "caption"`` derived from the ES ``_index`` name.
  Only populated when a highlight fragment is present on the hit.
  First write per (global_id, kind) wins (``setdefault``).
"""
from __future__ import annotations

from app.core.logger import get_logger
from app.repository.interfaces import LexicalSearcher
from app.schema.agent import RankerHit
from app.service.search import channel_health

log = get_logger(__name__)

# Map from ES index name (settings attribute value) to a stable kind label.
# Resolved at call time from the settings object so index names stay configurable.
_KIND_UNKNOWN = "unknown"


def _index_to_kind(idx: str | None, settings) -> str:
    """Derive a stable kind label from an ES index name using settings constants."""
    if idx is None:
        return _KIND_UNKNOWN
    if idx == settings.es_index_ocr:
        return "ocr"
    if idx == settings.es_index_asr:
        return "asr"
    if idx == settings.es_index_captions:
        return "caption"
    return _KIND_UNKNOWN


def split_bm25_by_channel(
    hits: list[RankerHit], settings
) -> list[list[RankerHit]]:
    """Partition merged BM25 hits into per-channel ranker lists (F2 de-collapse).

    The repo queries asr/ocr/captions in one call and tags each hit ``source="bm25"``
    with ``snippet_kind`` = the matching ES index. Fusion then weights the whole
    channel by ``max(ASR, OCR)`` and cannot reinforce a keyframe matched in two
    text channels (one merged list dedupes it to a single rank).

    This splits the hits by kind into separate lists, re-ranks each 0..n by score,
    and re-tags ``source = "bm25_asr" | "bm25_ocr" | "bm25_caption"`` so:
      * each text facet weights its own channel 1:1 (see ``_facet_to_channel``), and
      * a keyframe present in >1 channel appears in >1 list → weighted_rrf sums it.

    Hits whose index is unrecognised stay under ``source="bm25"`` (never dropped).
    Returns one list per non-empty channel bucket (order: asr, ocr, caption, bm25).
    """
    order = ("bm25_asr", "bm25_ocr", "bm25_caption", "bm25")
    buckets: dict[str, list[RankerHit]] = {}
    for h in hits:
        kind = _index_to_kind(h.snippet_kind, settings)
        src = f"bm25_{kind}" if kind in ("asr", "ocr", "caption") else "bm25"
        buckets.setdefault(src, []).append(h)

    lists: list[list[RankerHit]] = []
    for src in order:
        group = buckets.get(src)
        if not group:
            continue
        group.sort(key=lambda x: x.score, reverse=True)
        lists.append(
            [h.model_copy(update={"source": src, "rank": i}) for i, h in enumerate(group)]
        )
    return lists


async def bm25_search(
    repo: LexicalSearcher,
    text: str,
    settings,
    top_k: int = 300,
    indices: list[str] | None = None,
    source: str = "bm25",
) -> tuple[list[RankerHit], dict[str, dict[str, str]]]:
    """Run multi-index BM25 across transcripts / OCR / captions.

    Args:
        repo: LexicalSearcher implementation (owns the ES client).
        text: query string; blank/whitespace-only short-circuits to ``([], {})``.
        settings: app Settings — supplies the three ES index names.
        top_k: max hits to request from the repo.
        indices: which ES indices to ask; ``None`` → all three (unchanged behaviour).
            Facet routing asks ONE index with only the phrases meant for it, so the
            query no longer carries the other channels' words into this one.
        source: ranker name stamped on every hit AND the ``channel_health`` key. A caller
            asking a single index must pass its own name: the health map is keyed by this
            string, so reusing ``"bm25"`` would make the narrow call overwrite the main
            channel's entry (the same collision ``expand_keywords_vn`` had to undo with
            ``channel_health.transfer``).

    Returns:
        ``(hits, snippets)`` tuple.
        ``hits``     — RankerHit list stamped with ``source``; ``[]`` on empty query or error.
        ``snippets`` — side-map ``global_id → {kind: fragment}``; ``{}`` on empty/error.
    """
    if not text.strip():
        return ([], {})

    if indices is None:
        indices = [
            settings.es_index_asr,
            settings.es_index_ocr,
            settings.es_index_captions,
        ]

    try:
        hits = await repo.bm25_search(
            text=text,
            indices=indices,
            top_k=top_k,
            source=source,
        )
    except Exception as exc:  # noqa: BLE001 — never crash the request path
        log.warning("bm25_search.failed", error=str(exc), indices=indices)
        channel_health.record_error(source, exc)
        return ([], {})

    # Build side-map: global_id → {kind: fragment}.
    # First write per (global_id, kind) wins; only populated for truthy snippets.
    snippets: dict[str, dict[str, str]] = {}
    for hit in hits:
        if not hit.text_snippet:
            continue
        kind = _index_to_kind(hit.snippet_kind, settings)
        entry = snippets.setdefault(hit.global_id, {})
        entry.setdefault(kind, hit.text_snippet)

    channel_health.record_ok(source, len(hits))
    return (hits, snippets)
