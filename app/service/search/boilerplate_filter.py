"""Soft down-weight of cross-video boilerplate keyframes (logos / slates / blanks /
heavily-repeated program framing) using a precomputed corpus SPREAD map.

spread[(video, frame_idx)] = # distinct other videos containing a near-identical
frame (built offline by scripts/build_boilerplate_spread_map.py). We multiply a
fused hit's score by ``(1 - beta * spread/spread_max)`` — a SOFT, reversible nudge:

- beta = 0.0      → no-op (feature off).
- 0 < beta < 1    → true boilerplate (spread≈spread_max) sinks toward the bottom,
                    repetitive-but-real content (low spread) barely moves.
- beta = 1.0      → most-universal boilerplate scored to ~0.

Why multiplicative: auto-scales to any RRF score magnitude (no unit tuning), and
never makes a score negative. Reversible by design — data is never deleted; flip
``boilerplate_downweight_beta`` back to 0 to restore exact prior ranking.

The map is keyed ``f"{video_id}_{frame_idx}"`` (matches the local dense channel's
global_id); we look up by (video_id, frame_idx) so the key format is irrelevant.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from app.core.logger import get_logger
from app.schema.agent import FusedHit

log = get_logger(__name__)

# repo root: app/service/search/<file>.py → parents[3]. Relative map paths are
# anchored here so the lookup works regardless of the process CWD (systemd, eval
# scripts, `cd app && uvicorn`), not just docker WORKDIR /app.
_ROOT = Path(__file__).resolve().parents[3]


@lru_cache(maxsize=4)
def _load_spread_map(path: str) -> tuple[dict[str, int], int]:
    """Return ({"vid_frameidx": spread}, spread_max). Empty + 0 on any failure."""
    p = Path(path)
    if not p.is_absolute():
        p = _ROOT / p
    try:
        with open(p, encoding="utf-8") as fh:
            raw = json.load(fh)
        meta = raw.pop("_meta", {})
        spread_max = int(meta.get("spread_max") or (max(raw.values()) if raw else 1))
        log.info("boilerplate spread map loaded", path=str(p), n=len(raw), spread_max=spread_max)
        return raw, max(spread_max, 1)
    except FileNotFoundError:
        # ERROR (not warning): beta>0 was set but the map is missing → the filter
        # would silently no-op, which looks like "down-weight isn't working".
        log.error("boilerplate spread map missing — down-weight silently disabled", path=str(p))
        return {}, 1
    except Exception as exc:  # noqa: BLE001 — never block search on a bad map file
        log.error("boilerplate spread map load failed", path=path, error=str(exc))
        return {}, 1


def downweight_boilerplate(
    fused: list[FusedHit], beta: float, spread_map_path: str
) -> list[FusedHit]:
    """Scale each hit's rrf_score by (1 - beta*spread/spread_max), then re-sort desc.

    No-op when beta<=0 or the map is empty. Mutates rrf_score in place (the fused
    list is request-local), so the returned order reflects the penalty.
    """
    if beta <= 0:
        return fused
    spread, spread_max = _load_spread_map(spread_map_path)
    if not spread:
        return fused
    for h in fused:
        s = spread.get(f"{h.video_id}_{h.frame_idx}")
        if s:
            factor = 1.0 - beta * (s / spread_max)
            h.rrf_score *= factor if factor > 0.0 else 0.0
    fused.sort(key=lambda h: (-h.rrf_score, h.global_id))
    return fused
