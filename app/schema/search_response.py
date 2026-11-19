"""HTTP response models for KIS / VKIS retrieval endpoints."""
from __future__ import annotations

from pydantic import BaseModel, Field


class AppliedDecomposition(BaseModel):
    """What the search actually applied — surfaced to the UI as chips (Hybrid-B).

    ocr_terms/asr_terms intentionally omitted: no pipeline produces them.
    """

    objects: list[str] = Field(default_factory=list)
    expanded: list[str] = Field(default_factory=list)
    # EN thực dụng cho kênh dense lượt này: override của client hoặc bản dịch của engine;
    # rỗng khi dịch bị bỏ (fast path tắt) hoặc hỏng (bridge degrade về câu gốc).
    query_en: str = ""


class KeyframeHit(BaseModel):
    """A single ranked keyframe (KIS result row)."""

    global_id: str
    video_id: str
    frame_idx: int
    pts_time: float | None = None
    score: float
    source_ranks: dict[str, int] = Field(default_factory=dict)
    keyframe_url: str | None = None
    objects: list[str] = Field(default_factory=list)
    ocr_snippet: str | None = None
    asr_snippet: str | None = None


class VideoFrameHit(BaseModel):
    """A ranked unique video with its representative keyframe (VKIS result row)."""

    video_id: str
    frame_idx: int  # representative keyframe for this video
    global_id: str
    score: float  # aggregated score across the video's hits
    n_hits: int = 1
    pts_time: float | None = None
    keyframe_url: str | None = None


class KisSearchResponse(BaseModel):
    query: str
    total: int
    took_ms: float | None = None
    hits: list[KeyframeHit]
    applied: AppliedDecomposition | None = None
    # EN THẬT đã dùng lượt này cho kênh dense (override của client hoặc bản dịch engine;
    # rỗng khi không có). Đặt top-level để client A/B đầu vào dense không phải đọc lồng.
    query_en: str = ""
    # Echo khoá phạm vi đã ÁP DỤNG (đã lọc khoá lạ) — client/e2e đối chiếu lực boost
    # của lượt mà không phải đoán từ xếp hạng.
    pham_vi: list[str] = Field(default_factory=list)


class VkisSearchResponse(BaseModel):
    total: int
    took_ms: float | None = None
    hits: list[VideoFrameHit]
