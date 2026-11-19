"""HTTP request models for KIS / VKIS retrieval endpoints."""
from __future__ import annotations

import math

from pydantic import BaseModel, Field, field_validator


class KisSearchRequest(BaseModel):
    """Textual KIS query body."""

    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=100, ge=1, le=200)
    use_object_filter: bool = Field(
        default=False,
        description="Extract OIV4 entities from query and AND-filter. Mac dinh TAT: "
        "A/B lien tiep tren bed BTC gold 37 de (08/08/2026, cung engine, cach nhau 6 "
        "phut) cho thay bat co lam giam diem o moi do sau, khong phai nhieu mot chieu "
        "(KIS BTC_FINAL 0.493->0.450, tong 37 de 0.434->0.401; R@20 0.500->0.464, "
        "R@50 0.536->0.500). "
        "Frontend va harness cham diem da tu gui/mac dinh false; nguoi goi API truc "
        "tiep (batch, script, submission) van co the bat lai bang chip.",
    )
    expand: bool = Field(
        default=True, description="DeepSeek paraphrase/decompose before encoding."
    )
    objects: list[str] | None = Field(
        default=None,
        max_length=16,
        description="Override auto-extract; toggled object chips. None=auto.",
    )
    time_range: tuple[float, float] | None = Field(
        default=None,
        description="(start,end) seconds in-clip; post-fusion trim.",
    )
    text_boost: float | None = Field(
        default=None,
        gt=0,
        le=5,
        description="Multiplier on the lexical(bm25) channel weight.",
    )
    multi_query_n: int | None = Field(
        default=None,
        ge=0,
        le=8,
        description="Per-request dense RAG-fusion variants. None=global default. "
        "<=1 → NO LLM (raw query, fast interactive default); >=2 → LLM EN expansion (reasoning).",
    )
    dense_en: str | None = Field(
        default=None,
        max_length=2000,
        description="Pre-translated EN dense query. When set, the dense channel searches THIS "
        "verbatim and SKIPS the VN→EN LLM bridge; BM25 still runs on `query`. Pins the dense "
        "input so a run is reproducible, which is what makes any channel-level A/B readable.",
    )
    query_en: str = Field(
        default="",
        max_length=2000,
        description="EN do client TỰ DỊCH cho kênh dense. Khác rỗng (sau strip) → engine BỎ "
        "lượt gọi LLM dịch VN→EN, dùng đúng chuỗi này cho mọi kênh dense (CLIP/dense-EN); "
        "BM25/các kênh tiếng Việt vẫn chạy câu `query` gốc. Response top-level `query_en` "
        "phản chiếu EN thật đã dùng lượt này. Rỗng = engine tự dịch như cũ.",
    )
    kis_rerank: bool | None = Field(
        default=None,
        description="Per-request cascade VLM rerank override. None=global default. "
        "True only for opt-in reasoning on hard queries (adds latency).",
    )
    kis_rerank_top_n: int | None = Field(
        default=None,
        ge=1,
        le=100,
        description="Per-request override of how deep the cascade reranker reaches "
        "(kis_rerank_top_n). None=global default. Measured on the 211-query bed: gold sits "
        "inside top-50 for 60.7% of queries but at rank 1 for only 31.8%, so most of the "
        "reachable gain lives BELOW the default window of 30. Costs ~1 VLM call per extra "
        "candidate, so widening trades latency for rank.",
    )
    max_per_video: int | None = Field(
        default=None,
        ge=0,
        le=200,
        description="Per-request cap on keyframes/video in top_k. None=global default "
        "(interactive UI). 0 = no cap (batch/submission via AutoView passes 0).",
    )
    expand_confidence_gate: float | None = Field(
        default=None,
        description="Per-request override of the adaptive multi-query gate "
        "(kis_expand_confidence_gate). None=global default. Used for calibration sweeps.",
    )
    caption_dense_en: bool | None = Field(
        default=None,
        description="Per-request override of the EN-side caption dense channel "
        "(caption_dense_en_channel). None=global default. Asks captions_dense a second time "
        "with the EN translation the visual channel already paid for; no-op when the bridge is "
        "off, since there is no translation to ask with.",
    )
    facets: dict[str, float] | None = Field(
        default=None,
        description="Per-request facet weights {CLIP,ASR,OCR} for fusion, bypassing both the "
        "task prior and the per-query LLM classifier. None=routing_mode decides. Exists to "
        "measure the prior itself: TASK_PRIORS['kis'] gives the ~20-token-capped PE-Core "
        "channel 0.91 and the whole-sentence bge-m3 caption channel max(ASR,OCR)=0.19, and "
        "routed_fusion.py's own header calls those numbers PROVISIONAL and NOT recall-measured. "
        "Missing keys default to 0.0, so send all three.",
    )
    en_bridge: bool | None = Field(
        default=None,
        description="Per-request override of the VN->EN LLM bridge for the dense channel "
        "(kis_translate_fast_path). None=global default. False forces the dense encoder to "
        "see raw Vietnamese (no translate, no widen) — the deliberate 'floor' arm for "
        "measuring what KIS scores if the bridge is unavailable (offline exam room).",
    )
    # Chip phạm vi chủ đề (/copilot + /kis): cộng điểm nhóm được chọn, KHÔNG loại
    # hit ngoài nhóm (GT ~20–30% câu cùng chủ đề nằm nhóm lân cận).
    pham_vi: list[str] = Field(
        default_factory=list,
        max_length=8,
        description="Scope-group keys: boost matching video prefixes, additive only — "
        "never filters. Valid: nau_an the_thao tin_tuc bai_giang phong_su; unknown keys "
        "ignored. Map + factor: app/service/search/pham_vi.py.",
    )

    @field_validator("time_range")
    @classmethod
    def _validate_time_range(
        cls, v: tuple[float, float] | None
    ) -> tuple[float, float] | None:
        if v is None:
            return v
        start, end = v
        if math.isnan(start) or math.isnan(end) or math.isinf(start) or math.isinf(end):
            raise ValueError("time_range values must be finite numbers, not NaN or inf")
        if not (0 <= start <= end):
            raise ValueError(
                f"time_range requires 0 <= start <= end, got start={start}, end={end}"
            )
        return v


class VkisSearchRequest(BaseModel):
    """VKIS knobs. The clip itself is uploaded as multipart in the router."""

    top_k: int = Field(default=100, ge=1, le=200)


class KisSimilarRequest(BaseModel):
    """Find keyframes visually similar to a given keyframe by global_id."""

    # Frame index is the 8-padded SSOT (make_global_id -> f"{vid}_{frame:08d}"). The
    # loose `\d+` let a non-canonical id (e.g. K01_V001_5) pass validation and then
    # silently miss the Milvus PK, returning [] instead of a clear 422.
    global_id: str = Field(pattern=r"^[A-Za-z]\d+_V\d+_\d{8}$")
    top_k: int = Field(default=100, ge=1, le=200)


class KisObjectsRequest(BaseModel):
    """Extract object labels from a free-text query (object-chip endpoint)."""

    query: str = Field(min_length=1, max_length=2000)
