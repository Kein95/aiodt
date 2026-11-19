"""Composite Q&A ranking — pure, no I/O.

Final Q&A rank blends retrieval relevance with VLM answer confidence:

    score = α · retrieval_score + (1 − α) · confidence

α defaults to 0.4 (an initial guess to be tuned on eval, range [0.3, 0.7]):
confidence is weighted higher because a correctly answered keyframe is a
stronger signal than its raw retrieval rank for Q&A.
"""
from __future__ import annotations

from app.schema.qa import QaHit


def composite_score(retrieval_score: float, confidence: float, alpha: float = 0.4) -> float:
    """α·retrieval + (1−α)·confidence."""
    return alpha * retrieval_score + (1.0 - alpha) * confidence


def rank_by_composite(hits: list[QaHit], alpha: float = 0.4) -> list[QaHit]:
    """Set each hit's composite ``score`` and return sorted (best first).

    Deterministic tie-break by ``global_id`` so equal scores order stably.
    """
    for hit in hits:
        hit.score = composite_score(hit.retrieval_score, hit.confidence, alpha)
    return sorted(hits, key=lambda h: (-h.score, h.global_id))
