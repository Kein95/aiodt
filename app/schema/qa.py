"""Q&A schemas — visual question answering over retrieved keyframes."""
from __future__ import annotations

from pydantic import BaseModel, Field


class QaAnswerRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=100, ge=1, le=200)
    # Ghim MỘT khung do người soi chọn: có đủ hai trường thì bỏ retrieval, chỉ hỏi VLM
    # đúng khung đó (~1 lần gọi thay vì quạt cả pool). Dùng cho "Chạy lại VQA với khung
    # này" ở QaView sau khi người soi đổi khung minh chứng — đáp án QA gắn với khung
    # ("con số trên cân" đổi khung là đổi số), lượt chạy đầu không nói gì cho khung mới.
    video_id: str | None = None
    frame_idx: int | None = Field(default=None, ge=0)
    # Người soi TỰ DỊCH (hộp bản dịch ở QaView echo lại): retrieval dùng đúng chuỗi này
    # cho kênh dense, bỏ lượt LLM dịch — cùng hợp đồng với KisSearchRequest.query_en.
    query_en: str | None = None
    # Chip phạm vi chủ đề: chỉ tác động lên retrieval (kis core), VLM ghim khung không dính.
    pham_vi: list[str] = Field(default_factory=list, max_length=8)


class QaHit(BaseModel):
    """One answered keyframe (Q&A result row)."""

    global_id: str
    video_id: str
    frame_idx: int
    pts_time: float | None = None
    answer: str
    confidence: float
    retrieval_score: float
    score: float  # composite of retrieval_score + confidence
    # False khi VLM khong tra dung JSON cau hoi -> answer la raw text voi confidence
    # placeholder 0.5 (chi metadata, khong doi xep hang). None tren hang fallback
    # chi-truy-xuat hoac hang mo rong 51-100.
    parsed: bool | None = None
    # Conformal answer SET (VBS PraK): the top answers covering the score mass, to
    # submit when no single answer is confident. Empty on the plain single-answer path.
    answer_set: list[str] = Field(default_factory=list)
    keyframe_url: str | None = None
    # Reserved (unpopulated in Phase 1): the source ASR/transcript segment + its
    # start time, surfaced beside the answer for grounding. A later slice fills
    # these from the matched lexical channel; today they default None.
    source_segment: str | None = None
    source_t0: float | None = None


class QaAnswerResponse(BaseModel):
    query: str
    total: int
    took_ms: float | None = None
    hits: list[QaHit]
    # EN thực dụng kênh dense lượt này (override của client > bản dịch engine; rỗng khi
    # cầu dịch hỏng). None trên lượt ghim-khung — lượt đó bỏ retrieval nên không có
    # bản dịch nào "đang được dùng".
    query_en: str | None = None
