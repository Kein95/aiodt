"""Video-level ASR prior: what a video TALKS about, nudging the frames retrieved from it.

The frame-level ASR channel only covers 62 of 1478 videos, because timestamped speech for the
whole corpus means running ASR ourselves. Video-level speech, on the other hand, is available for
1475 videos at no cost. It cannot say WHERE in a video something was said, so it is not a
retrieval channel — it is a prior over videos, applied to whatever the visual channel already
found.

Deliberately a post-fusion score nudge rather than an RRF ranker list: a video-level match names
a video, not a frame, so it has no ranking of its own to fuse. This mirrors
``downweight_boilerplate``, which adjusts fused scores in the same place for the same reason.

Rank 1 is protected downstream by ``_restore_dense_head``, so this may reorder everything below
the head but cannot take the head away from the visual channel.
"""
from __future__ import annotations

from app.core.logger import get_logger
from app.schema.agent import FusedHit

log = get_logger(__name__)


def normalize_video_scores(scores: dict[str, float]) -> dict[str, float]:
    """Scale raw BM25 scores to 0..1 against the best-matching video.

    BM25 scores are not comparable between queries — they depend on term rarity and how many
    videos matched — so an absolute threshold or a raw multiplier would mean something different
    on every query. Relative-to-best keeps the knob's meaning fixed.
    """
    if not scores:
        return {}
    top = max(scores.values())
    if top <= 0:
        return {}
    return {vid: s / top for vid, s in scores.items()}


def apply_video_prior(
    fused: list[FusedHit], scores: dict[str, float], alpha: float
) -> list[FusedHit]:
    """Scale each hit's fused score by ``1 + alpha * prior(video)`` and re-sort.

    Frames from videos that never mention the query keep their score exactly, so the prior can
    only promote — it never pushes an unmatched video down on its own account, it just lets
    matched ones rise past it.
    """
    if alpha <= 0 or not scores or not fused:
        return fused
    prior = normalize_video_scores(scores)
    if not prior:
        return fused
    for hit in fused:
        weight = prior.get(hit.video_id)
        if weight:
            hit.rrf_score *= 1.0 + alpha * weight
    return sorted(fused, key=lambda h: h.rrf_score, reverse=True)
