"""ASR chunk cleaning + timestamp→frame mapping for QA Text-RAG (pure, local-testable).

PhoWhisper emits segment timestamps that can MISS ``t0`` (interpolate from the previous chunk's
end — don't drop the text) or ``t1`` (bound by the next chunk's start, never an open 1e9 window
that floods the video). The answering step maps a chosen chunk's ``t0`` to the nearest keyframe
by ``pts_time`` — fps is derived per video from map-keyframes, NOT hardcoded, and nearest-frame
absorbs the ±drift of segment-level timestamps.
"""
from __future__ import annotations


def clean_chunks(raw: list[dict], default_window: float = 60.0) -> list[tuple[float, float, str]]:
    """``raw`` = [{t0, t1, text}] (t0/t1 may be None) → [(t0, t1, text)] with gaps filled.

    Missing ``t0`` ← previous chunk's end (keeps answer text attached); missing ``t1`` ← next
    chunk's ``t0`` (or ``t0 + default_window`` for the last chunk).
    """
    out: list[tuple[float, float, str]] = []
    prev_end = 0.0
    for j, c in enumerate(raw):
        t0 = c.get("t0")
        t0 = prev_end if t0 is None else float(t0)
        t1 = c.get("t1")
        if t1 is None:
            nxt = raw[j + 1].get("t0") if j + 1 < len(raw) else None
            t1 = float(nxt) if nxt is not None else t0 + default_window
        t1 = max(float(t1), t0)  # guard against inverted/garbled timestamps (t1 < t0)
        out.append((t0, t1, c.get("text", "")))
        prev_end = t1
    return out


def timestamp_to_frame(t0: float, keyframes: list[tuple[int, float]]) -> int | None:
    """Map a timestamp (sec) → the frame_idx whose ``pts_time`` is nearest.

    ``keyframes`` = (frame_idx, pts_time) for the video. Nearest-by-time (not ``round(t0*fps)``)
    so it works regardless of fps and tolerates segment-level timestamp drift. Empty → None.
    """
    if not keyframes:
        return None
    return min(keyframes, key=lambda kf: abs(kf[1] - t0))[0]
