"""Maximal Marginal Relevance (MMR) diversification — pure, no I/O.

Greedy re-ranking that trades relevance against redundancy so the top results
aren't N near-duplicate frames of the same shot. Two redundancy signals:

- **visual**: cosine similarity to already-selected items that have embeddings.
- **temporal**: a same-video hit within ``gap_seconds`` of an already-selected
  hit takes a hard penalty, so one scene can't flood the page.

``embeddings`` may be partial — BM25/object hits often lack a vector — and any
missing vector simply skips the visual redundancy term for that item.
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

from app.schema.agent import FusedHit

# Subtracted from a candidate's MMR score when it is in the same video as, and
# within gap_seconds of, an already-selected hit. Large enough to defer the
# near-duplicate behind any genuinely different candidate, but it can still be
# picked once nothing else remains.
_GAP_PENALTY = 1.0


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _normalize_relevance(candidates: list[FusedHit]) -> dict[str, float]:
    """Min-max normalize rrf_score into [0, 1] for the relevance term."""
    scores = [c.rrf_score for c in candidates]
    lo, hi = min(scores), max(scores)
    if hi <= lo:
        return {c.global_id: 1.0 for c in candidates}
    span = hi - lo
    return {c.global_id: (c.rrf_score - lo) / span for c in candidates}


def cap_per_video(hits: list[FusedHit], max_per_video: int) -> list[FusedHit]:
    """Keep at most ``max_per_video`` hits per video, preserving input order.

    Stops one video flooding the result page at any time gap — complements MMR's
    temporal gap (which only spaces same-shot hits <gap_seconds apart). ``max_per_video``
    <= 0 disables the cap (returns input unchanged).
    """
    if max_per_video <= 0:
        return hits
    seen: dict[str, int] = {}
    out: list[FusedHit] = []
    for h in hits:
        c = seen.get(h.video_id, 0)
        if c < max_per_video:
            out.append(h)
            seen[h.video_id] = c + 1
    return out


def mmr(
    candidates: list[FusedHit],
    embeddings: Mapping[str, Sequence[float]],
    lambda_: float = 0.7,
    gap_seconds: float = 15.0,
    top_k: int = 100,
) -> list[FusedHit]:
    """Diversify candidates via MMR.

    Args:
        candidates: fused candidates (any order; relevance comes from rrf_score).
        embeddings: ``global_id -> vector`` for visual redundancy. May be partial.
        lambda_: relevance weight (1.0 = pure relevance, 0.0 = pure diversity).
        gap_seconds: same-video temporal window that triggers the gap penalty.
        top_k: number of results to return.

    Returns:
        Re-ranked FusedHit list (length ≤ top_k). Deterministic for fixed input.
    """
    if not candidates:
        return []

    relevance = _normalize_relevance(candidates)
    remaining = list(candidates)
    selected: list[FusedHit] = []

    while remaining and len(selected) < top_k:
        best: FusedHit | None = None
        best_score = -math.inf
        for cand in remaining:
            redundancy = 0.0
            cand_vec = embeddings.get(cand.global_id)
            if cand_vec is not None and selected:
                sims = [
                    _cosine(cand_vec, embeddings[s.global_id])
                    for s in selected
                    if s.global_id in embeddings
                ]
                if sims:
                    redundancy = max(sims)

            score = lambda_ * relevance[cand.global_id] - (1.0 - lambda_) * redundancy

            if cand.pts_time is not None:
                for s in selected:
                    if (
                        s.video_id == cand.video_id
                        and s.pts_time is not None
                        and abs(s.pts_time - cand.pts_time) < gap_seconds
                    ):
                        score -= _GAP_PENALTY
                        break

            if score > best_score:  # strict > keeps input order on ties → deterministic
                best_score = score
                best = cand

        assert best is not None  # remaining non-empty ⇒ a best was chosen
        selected.append(best)
        remaining.remove(best)

    return selected
