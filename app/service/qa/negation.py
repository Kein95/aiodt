"""Shared 'non-answer' detector — ONE definition for both the eval extractor and the app
VQA-fallback voting (DRY). A VLM confidently NEGATES what it cannot see ("không có … trong
hình", "không xác định"); treating those as non-answers is hard-won from the in-session Ebola
hallucination, so a real content guess from another frame is preferred over a confident negation.
"""
from __future__ import annotations

_NEGATIONS = (
    "không xác định",
    "không thể xác định",
    "không có",
    "không được nhắc",
    "không rõ",
    "không nhận",
    "no answer",
    "không tìm",
)


def is_nonanswer(text: str) -> bool:
    low = (text or "").lower()
    return any(p in low for p in _NEGATIONS)
