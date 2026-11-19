"""Shot/scene unit (Phase 2) — retrieval granularity above raw keyframes.

A shot groups the keyframes between two TransNetV2 boundaries and carries the spoken
(ASR) + on-screen (OCR) text whose timestamps fall inside it, plus a pooled visual
representative. Long 20-min news digests cover many stories; shot units let retrieval
(and TRAKE's ordered-event DP) operate at moment granularity instead of flooding.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class Shot(BaseModel):
    video_id: str
    shot_idx: int
    start_frame: int
    end_frame: int
    start_sec: float
    end_sec: float
    keyframes: list[int] = Field(default_factory=list)  # frame_idx of member keyframes
    emb: list[float] | None = None  # pooled visual rep (PE-Core), None until built on Colab
    asr: str = ""  # spoken text overlapping [start_sec, end_sec]
    ocr: str = ""  # on-screen text of member keyframes
