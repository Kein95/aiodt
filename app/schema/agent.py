"""Internal retrieval types passed between ranker → fusion → diversify stages.

These are NOT HTTP response models — they carry intermediate scoring state.
Response models live in :mod:`app.schema.search_response`.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class RankerHit(BaseModel):
    """One result from a single ranker (dense / bm25 / object), pre-fusion."""

    global_id: str
    video_id: str
    frame_idx: int
    score: float = 0.0  # raw ranker score (cosine / BM25 / detection score)
    rank: int = 0  # 0-based position in this ranker's own list
    source: str = "unknown"  # ranker name, e.g. "dense_pe_core", "bm25", "object"
    # ES-highlight matched fragment + originating index name;
    # carried out-of-band to the final hit, dropped at fusion
    text_snippet: str | None = None
    snippet_kind: str | None = None


class FusedHit(BaseModel):
    """A candidate after RRF fusion across rankers."""

    global_id: str
    video_id: str
    frame_idx: int
    rrf_score: float = 0.0
    source_ranks: dict[str, int] = Field(default_factory=dict)  # source -> 0-based rank
    pts_time: float | None = None  # filled by controller from Mongo before MMR
