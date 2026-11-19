"""Dense (vector ANN) search orchestration — thin async wrappers over a repo.

These functions own no store logic; they delegate to a :class:`DenseSearcher`
(typically the Milvus repository) and add only the cross-cutting concerns:
empty-query guarding, error containment (a store hiccup must never crash the
request path), and — for the multi-vector path — merging several query vectors
into one ranked list.

The multi-vector path serves VKIS, where a clip is encoded into several pooled
vectors (e.g. mean + max pooling). Each vector is searched independently and the
results are merged by keeping the MAX score per keyframe, so a keyframe that any
single pooled vector ranks highly bubbles to the top.
"""
from __future__ import annotations

import asyncio

from app.core.logger import get_logger
from app.repository.interfaces import DenseSearcher
from app.schema.agent import RankerHit
from app.service.search import channel_health

log = get_logger(__name__)


async def dense_search(
    repo: DenseSearcher,
    collection: str,
    query_vector,
    top_k: int = 300,
    ef: int = 128,
    source: str = "dense",
) -> list[RankerHit]:
    """Run a single dense ANN search and return ranked hits (best first).

    Returns ``[]`` for an empty/falsy query vector or any store error rather
    than raising — dense is one of several rankers and must degrade gracefully.
    """
    if not query_vector:
        return []
    try:
        hits = await repo.search(
            collection=collection,
            query_vector=query_vector,
            top_k=top_k,
            ef=ef,
            source=source,
        )
    except Exception as exc:  # noqa: BLE001 — never crash the request path
        log.warning(
            "dense_search_failed",
            collection=collection,
            source=source,
            error=str(exc),
        )
        channel_health.record_error(source, exc)
        return []
    channel_health.record_ok(source, len(hits))
    return hits


async def dense_search_multi(
    repo: DenseSearcher,
    collection: str,
    query_vectors: list,
    top_k: int = 300,
    ef: int = 128,
    source: str = "dense",
) -> list[RankerHit]:
    """Search several query vectors and merge by MAX score per keyframe.

    Used by VKIS where a clip yields multiple pooled vectors (mean + max). Each
    vector is searched concurrently; hits are merged keeping the highest score
    per ``global_id``, re-sorted descending, re-ranked (0-based), and capped at
    ``top_k``. Every output hit carries ``source=source``.
    """
    vectors = [v for v in (query_vectors or []) if v]
    if not vectors:
        return []

    try:
        results = await asyncio.gather(
            *(
                repo.search(
                    collection=collection,
                    query_vector=vector,
                    top_k=top_k,
                    ef=ef,
                    source=source,
                )
                for vector in vectors
            )
        )
    except Exception as exc:  # noqa: BLE001 — never crash the request path
        log.warning(
            "dense_search_multi_failed",
            collection=collection,
            source=source,
            n_vectors=len(vectors),
            error=str(exc),
        )
        channel_health.record_error(source, exc)
        return []

    merged: dict[str, RankerHit] = {}
    for hits in results:
        for hit in hits:
            existing = merged.get(hit.global_id)
            if existing is None or hit.score > existing.score:
                merged[hit.global_id] = hit

    ordered = sorted(merged.values(), key=lambda h: (-h.score, h.global_id))
    out: list[RankerHit] = []
    for rank, hit in enumerate(ordered[:top_k]):
        out.append(
            RankerHit(
                global_id=hit.global_id,
                video_id=hit.video_id,
                frame_idx=hit.frame_idx,
                score=hit.score,
                rank=rank,
                source=source,
            )
        )
    channel_health.record_ok(source, len(out))
    return out
