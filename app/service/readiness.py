"""Encoder warm-up readiness state, read by GET /api/v1/ready (G1.2).

WARM_ENCODER=1 loads the visual + VN text encoders sequentially at startup
(app.core.lifespan) instead of on the first request, so a Colab bootstrap can
hold off publishing the tunnel domain until real queries won't pay the
94-117s cold model-load cost. Plain module-level state is enough: exactly one
background task writes it (see lifespan's warm-up task), every request only
reads a snapshot.
"""
from __future__ import annotations

import time

_state = "disabled"  # disabled | pending | warming | ready | failed
_detail: str | None = None
_started_at: float | None = None
_finished_at: float | None = None


def mark_pending() -> None:
    global _state, _detail, _started_at, _finished_at
    _state, _detail, _finished_at = "pending", None, None
    _started_at = time.monotonic()


def mark_warming(stage: str) -> None:
    global _state, _detail
    _state, _detail = "warming", stage


def mark_ready() -> None:
    global _state, _detail, _finished_at
    _state, _detail = "ready", None
    _finished_at = time.monotonic()


def mark_failed(reason: str) -> None:
    global _state, _detail, _finished_at
    _state, _detail = "failed", reason
    _finished_at = time.monotonic()


def is_ready() -> bool:
    """True when there is nothing to wait for: warm-up disabled, or finished ok."""
    return _state in ("disabled", "ready")


def snapshot() -> dict:
    elapsed = None
    if _started_at is not None:
        end = _finished_at if _finished_at is not None else time.monotonic()
        elapsed = round(end - _started_at, 1)
    return {"state": _state, "detail": _detail, "elapsed_s": elapsed}
