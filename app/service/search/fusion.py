"""Reciprocal Rank Fusion (RRF) — pure, deterministic, no I/O.

RRF fuses N ranked lists by summing ``1/(k + rank)`` contributions per item.
Because it is rank-only (it ignores raw scores), it needs no score normalization
across heterogeneous rankers — dense cosine, BM25, and object filter all fuse
cleanly. k=60 is the OpenSearch/TREC default that empirically matches tuned
normalization within a couple percent.
"""
from __future__ import annotations

from typing import Callable, Mapping

from app.schema.agent import FusedHit, RankerHit


def weighted_rrf(
    ranker_lists: list[list[RankerHit]],
    weights: Mapping[str, float] | Callable[[str], float] | None = None,
    k: int = 60,
    top_k: int | None = None,
) -> list[FusedHit]:
    """Fuse rank-ordered ranker lists into one RRF-scored list, weighted PER SOURCE.

    Query-routed fusion (Phase 2): a per-channel weight scales each ranker's
    ``1/(k+rank)`` contribution, so a query type can emphasise the channel that
    carries its answer (KIS→visual, QA→text/spoken) without re-normalising scores.
    Measured on synthetic-GT: flat fusion dilutes the strong channel; weighting
    recovers it.

    Args:
        ranker_lists: each inner list is one ranker's hits in rank order (index 0 =
            best). The list order is authoritative — a hit's own ``rank`` is ignored.
        weights: ``{source: weight}`` mapping OR a ``source -> weight`` callable OR
            ``None`` (all weights 1.0 → identical to flat ``rrf``). A weight ≤ 0
            drops that source from the fusion entirely. Missing source → 1.0.
        k: RRF constant; larger k flattens the contribution curve.
        top_k: optional truncation of the fused output.

    Returns:
        FusedHit list sorted by ``(-rrf_score, global_id)`` (deterministic tie break).
    """
    if weights is None:
        weight_of: Callable[[str], float] = lambda _s: 1.0
    elif callable(weights):
        weight_of = weights
    else:
        weight_of = lambda s: float(weights.get(s, 1.0))

    fused: dict[str, FusedHit] = {}
    for ranker_list in ranker_lists:
        for position, hit in enumerate(ranker_list):
            w = weight_of(hit.source)
            if w <= 0.0:
                continue  # explicit 0-weight → channel dropped
            contribution = w / (k + position + 1)  # 1-based rank in the formula
            entry = fused.get(hit.global_id)
            if entry is None:
                entry = FusedHit(
                    global_id=hit.global_id,
                    video_id=hit.video_id,
                    frame_idx=hit.frame_idx,
                    rrf_score=0.0,
                )
                fused[hit.global_id] = entry
            entry.rrf_score += contribution
            # Keep the best (lowest) rank if a ranker emits a duplicate id.
            prev = entry.source_ranks.get(hit.source)
            if prev is None or position < prev:
                entry.source_ranks[hit.source] = position

    ordered = sorted(fused.values(), key=lambda h: (-h.rrf_score, h.global_id))
    return ordered if top_k is None else ordered[:top_k]


def rrf(
    ranker_lists: list[list[RankerHit]],
    k: int = 60,
    top_k: int | None = None,
) -> list[FusedHit]:
    """Flat RRF — ``weighted_rrf`` with all weights 1.0 (back-compat, unchanged behavior)."""
    return weighted_rrf(ranker_lists, None, k=k, top_k=top_k)
