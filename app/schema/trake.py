"""TRAKE schemas — ordered multi-event keyframe tracking.

A TRAKE query describes an action that unfolds over several moments. We decompose
it into ordered sub-events, find candidate keyframes per event, then align them
into a chronological per-video sequence. Scoring is **partial credit**: a video
that matches 3 of 5 events scores 0.6, never 0 — so frames may be ``None`` for
skipped events internally (the CSV writer later fills them).
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class SubEvent(BaseModel):
    """One ordered moment of the tracked action."""

    description: str
    keywords: list[str] = Field(default_factory=list)
    # Pre-computed by the SINGLE decompose LLM call so per-event search needs 0 LLM:
    en_queries: list[str] = Field(default_factory=list)  # EN visual variants → dense channel (skip translate)
    objects: list[str] = Field(default_factory=list)     # OIV4 entities → object filter (skip extract)
    order: int


class CandidateFrame(BaseModel):
    """A keyframe candidate for one event within one video."""

    video_id: str
    frame_idx: int
    pts_time: float | None = None
    score: float = 0.0  # retrieval similarity (chain proxy + tie-break)


class TrakeSequence(BaseModel):
    """Best alignment of events onto one video. ``frames[i] is None`` = skipped."""

    video_id: str
    frames: list[int | None]
    matched_count: int
    score: float  # matched_count / N — the BTC partial-credit R-score
    sim_sum: float = 0.0


class TrakeHit(BaseModel):
    """A ranked TRAKE result row. ``frames`` is CSV-ready (no None)."""

    video_id: str
    frames: list[int]  # None-free, completed for Codabench CSV
    raw_frames: list[int | None]  # with None markers (UI shows placeholder)
    matched_count: int
    score: float
    pts_times: list[float | None] = Field(default_factory=list)
    keyframe_urls: list[str | None] = Field(default_factory=list)  # per-frame image URL for the UI
    # An alternative frame combination for a video already emitted above. Its frames were
    # never aligned by the DP, so `matched_count`, `score` and the None-markers in
    # `raw_frames` all describe the ROW IT CAME FROM, not this one. Without this flag a
    # variant renders as a fully verified match every time, whatever frames it holds.
    is_variant: bool = False


class TrakeSolveRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=100, ge=1, le=200)
    # Pinned EN translation, one per event, in the same order decompose() emits them
    # (E1, E2, ... by line position). Mirrors KisSearchRequest.dense_en: skips each
    # event's own VN→EN LLM bridge call. Length must match the decomposed event count
    # or it is ignored (silently falls back to live translation — a caller that gets
    # the split wrong should not corrupt the run, just lose the pin).
    event_en: list[str] | None = Field(
        default=None,
        description="pinned EN translation per event, same order as E1/E2/…; length "
        "mismatch with the decomposed event count is ignored",
    )
    # Eval-only knob (phien-ban-giao mục 13.4/15.7): lets the harness sweep the variant-row
    # spend cap per request instead of restarting the server per value. None = production
    # default (settings.trake_variant_per_video). A second field named `variant_budget` briefly
    # existed alongside this one (mục 14.2a) — same intent, colliding name — and was removed;
    # this is the only knob for "rows per video before moving on".
    variant_per_video: int | None = Field(
        default=None,
        description="caps alternate-frame-combo rows per video before moving to the next "
        "video (see sequence_aggregator.aggregate_sequences); None = settings default "
        "(settings.trake_variant_per_video)",
    )
    # Eval-only knob (T-cov). Same shape as variant_per_video: per request, no restart.
    # An unknown value raises instead of falling back — an arm that silently scores the
    # default would be reported as "no effect".
    rank_key: str | None = Field(
        default=None,
        pattern="^(best_rank|coverage)$",
        description="stage-1 video sort key: best_rank (default, shipped) or coverage "
        "(matched_count/N first, best_rank as tie-break)",
    )
    # Chip phạm vi chủ đề: boost mềm cho retrieval từng sự kiện (kis core bên dưới).
    pham_vi: list[str] = Field(default_factory=list, max_length=8)


class TrakeSolveResponse(BaseModel):
    query: str
    n_events: int
    total: int
    took_ms: float | None = None
    hits: list[TrakeHit]
    # Mô tả VN từng sự kiện theo thứ tự E1, E2, … — client dùng làm truy vấn khi tra lẻ
    # KIS một sự kiện lệch. None chỉ khi bản cũ của server chưa có field (client tự chịu).
    events: list[str] | None = Field(default=None, description="decomposed event descriptions, E1..En order")
    # EN thực dụng từng sự kiện cho kênh dense (ghim event_en > bản dịch engine; rỗng khi
    # cầu dịch hỏng). Cùng thứ tự E1..En với `events` — UI echo để người soi thấy (và ghim
    # lại) đúng thứ engine hiểu từng bước.
    events_en: list[str] | None = Field(default=None, description="per-event EN translation actually used, E1..En order")
