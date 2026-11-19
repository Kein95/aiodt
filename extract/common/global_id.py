"""Canonical global_id helpers — single join key across all stores.

Canonical format: ``f"{video_id}_{frame_idx:08d}"`` where ``frame_idx`` is the
ORIGINAL video frame index from the BTC ``map-keyframes`` CSV (NOT the
1-based keyframe_seq). This is the value Codabench scores submissions
against, so using it directly as the join key trivializes lookup at scoring
time.

Path A workers (clip_features_import, oiv4_import, media_info_import) only
have ``keyframe_seq`` locally — they MUST resolve ``frame_idx`` via the
map-keyframes CSV before emitting global_id.

Example:
    >>> make_global_id("L21_V001", 25300)
    'L21_V001_00025300'
    >>> parse_global_id("L21_V001_00025300")
    ('L21_V001', 25300)
"""
from __future__ import annotations

import re

_PAD = 8
_PATTERN = re.compile(r"^(?P<video_id>.+)_(?P<frame_idx>\d{8})$")


def make_global_id(video_id: str, frame_idx: int) -> str:
    """Build canonical global_id.

    Args:
        video_id: Canonical video id, e.g. ``"L21_V001"``.
        frame_idx: ORIGINAL video frame index (>= 0). NOT keyframe_seq unless
            you explicitly know they are equal.

    Returns:
        ``f"{video_id}_{frame_idx:08d}"``.

    Raises:
        ValueError: ``frame_idx < 0`` or ``video_id`` empty.
    """
    if not video_id:
        raise ValueError("video_id must be non-empty")
    if frame_idx < 0:
        raise ValueError(f"frame_idx must be >= 0, got {frame_idx}")
    return f"{video_id}_{frame_idx:0{_PAD}d}"


def parse_global_id(global_id: str) -> tuple[str, int]:
    """Inverse of make_global_id. Raises ValueError on malformed input."""
    match = _PATTERN.match(global_id)
    if not match:
        raise ValueError(
            f"Malformed global_id: {global_id!r} "
            f"(expected 'video_id_<{_PAD}-digit-frame_idx>')"
        )
    return match.group("video_id"), int(match.group("frame_idx"))


def make_global_ids_from_seq(
    video_id: str, frame_indices: list[int]
) -> list[str]:
    """Bulk variant. Same semantics as make_global_id applied per element."""
    return [make_global_id(video_id, fi) for fi in frame_indices]
