"""In-memory per-channel retrieval health — tells 'empty' apart from 'broken'.

A ranker that returns ``[]`` because the query matched nothing is
INDISTINGUISHABLE, at the request boundary, from one that returned ``[]`` because
its store call threw (missing ES index, wrong Milvus collection, encoder-dim
mismatch). Every search wrapper therefore records :func:`record_ok` on a clean
return and :func:`record_error` in its except block; ``/health`` exposes the
snapshot so a silently-broken channel is visible instead of masquerading as empty.

Pure, process-local, dependency-free. Best-effort: recording never raises, so it
is safe to call from an except block on the request path.
"""
from __future__ import annotations

import time
from threading import Lock

_LOCK = Lock()
_STATE: dict[str, dict] = {}


def record_ok(channel: str, hits: int) -> None:
    """Mark ``channel`` as having queried its store successfully (0+ hits)."""
    with _LOCK:
        _STATE[channel] = {
            "state": "ok",
            "hits": int(hits),
            "last_error": None,
            "error_type": None,
            "ts": time.time(),
        }


def record_error(channel: str, exc: BaseException) -> None:
    """Mark ``channel`` as broken — its store call raised (not merely empty)."""
    with _LOCK:
        _STATE[channel] = {
            "state": "error",
            "hits": 0,
            "last_error": str(exc)[:500],
            "error_type": type(exc).__name__,
            "ts": time.time(),
        }


def transfer(channel: str, to_channel: str, restore: dict | None = None) -> None:
    """Move whatever is currently recorded under ``channel`` to ``to_channel``.

    Exists for callers stuck reusing ONE shared helper (with a hardcoded channel
    name baked into it) for two logically distinct calls in the same request —
    e.g. ``bm25_search()`` called once for the main query and once for keyword
    expansion, both recording under the literal ``"bm25"`` — where the second
    call's record_ok/record_error silently overwrites the first under that same
    key. Call this right after the second call: it relocates what that call just
    wrote to ``to_channel``, then (if ``restore`` is given — a snapshot of
    ``channel`` taken right after the FIRST call, before the second one ran) puts
    the first call's entry back under ``channel``. Best-effort like the rest of
    this module: unknown ``channel`` is a silent no-op.
    """
    with _LOCK:
        current = _STATE.get(channel)
        if current is not None:
            _STATE[to_channel] = dict(current)
        if restore is not None:
            _STATE[channel] = dict(restore)
        elif current is not None:
            _STATE.pop(channel, None)


def snapshot() -> dict[str, dict]:
    """Return a deep-ish copy of the per-channel health map (safe to mutate)."""
    with _LOCK:
        return {k: dict(v) for k, v in _STATE.items()}


def reset() -> None:
    """Clear all recorded state (tests / fresh process)."""
    with _LOCK:
        _STATE.clear()
