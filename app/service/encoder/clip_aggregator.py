"""Clip -> representative frames -> PE-Core embed -> mean+max pool. For VKIS.

A VKIS query may arrive as a short *clip*. We decode it (hard-capped at
``max_seconds`` so a runaway upload never blocks the request path), uniformly
sample a few frames, embed each via the same ``VisualEncoder`` used at ingest,
then mean+max pool the per-frame vectors (mean rewards consistent content, max
rewards a single strong match — both are searched independently downstream).

Representative-frame selection tries the DAKE selector; if it is not importable
(scipy/cv2 absent in the serving image) we silently fall back to uniform
sampling — robust, dependency-light, and the default in production today.

Heavy deps (imageio, numpy, PIL) import lazily inside methods so
``python -c "import app.main"`` stays green without the media stack installed.
"""
from __future__ import annotations

import os
from typing import Any

from app.core.logger import get_logger

log = get_logger(__name__)


def _try_import_dake():
    """Return the DAKE selection module if importable, else None (best-effort)."""
    try:
        import extract.workers.dake as dake  # type: ignore

        return dake
    except Exception:  # noqa: BLE001 — any import error -> uniform fallback.
        return None


class ClipAggregator:
    """Decode a short clip and aggregate PE-Core frame embeddings (mean+max).

    ``visual_encoder`` is a ``VisualEncoder`` exposing
    ``encode_image(PIL.Image) -> list[float]``; ``settings`` is stored for parity.
    """

    def __init__(self, settings: Any, visual_encoder: Any) -> None:
        self.settings = settings
        self.visual_encoder = visual_encoder

    def aggregate(self, clip_path: str, max_seconds: float = 25.0, n_frames: int = 8) -> dict:
        """Decode -> sample -> embed -> mean+max pool. Never raises on decode error.

        Returns ``{"mean": list[float], "max": list[float], "n_frames_used": int}``;
        any decode failure -> ``{"mean": [], "max": [], "n_frames_used": 0}``.
        ``max_seconds`` hard-caps frames read; ``n_frames`` bounds the sample.
        """
        empty = {"mean": [], "max": [], "n_frames_used": 0}

        if not clip_path or not os.path.isfile(clip_path):
            log.error("clip_aggregate_missing_file", clip_path=clip_path)
            return empty

        try:
            import imageio.v3 as iio
            import numpy as np
            from PIL import Image
        except Exception as exc:  # noqa: BLE001
            log.error("clip_aggregate_import_failed", error=str(exc))
            return empty

        try:
            frames = self._sample_frames(iio, np, clip_path, max_seconds, n_frames)
        except Exception as exc:  # noqa: BLE001 — decode failures degrade to empty.
            log.error("clip_aggregate_decode_failed", clip_path=clip_path, error=str(exc))
            return empty

        if not frames:
            log.warning("clip_aggregate_no_frames", clip_path=clip_path)
            return empty

        vectors: list[list[float]] = []
        for frame in frames:
            try:
                # frame is numpy HWC uint8 → PIL.Image → encoder vector.
                pil = Image.fromarray(np.asarray(frame, dtype=np.uint8))
                vec = self.visual_encoder.encode_image(pil)
                if vec:
                    vectors.append(list(vec))
            except Exception as exc:  # noqa: BLE001 — skip a bad frame, keep going.
                log.warning("clip_aggregate_frame_encode_failed", error=str(exc))

        if not vectors:
            log.warning("clip_aggregate_no_vectors", clip_path=clip_path)
            return empty

        stack = np.asarray(vectors, dtype=np.float32)
        mean_pool = stack.mean(axis=0)
        max_pool = stack.max(axis=0)
        k = int(stack.shape[0])

        log.info("clip_aggregate_ok", clip_path=clip_path, n_frames_used=k)
        return {
            "mean": mean_pool.tolist(),
            "max": max_pool.tolist(),
            "n_frames_used": k,
        }

    def _sample_frames(
        self, iio: Any, np: Any, clip_path: str, max_seconds: float, n_frames: int
    ) -> list:
        """Read frames inside the cap, then pick up to ``n_frames`` (DAKE or uniform).

        Clips longer than ``max_seconds`` are trimmed (never error) by reading only
        frames inside the cap; DAKE selection is attempted first but is optional.
        """
        fps = self._read_meta(iio, clip_path).get("fps") or 0.0

        # Cap frames read; unknown fps -> generous budget so we still sample.
        if fps and fps > 0:
            max_frames_in_cap = int(round(max_seconds * fps))
        else:
            max_frames_in_cap = max(n_frames * 30, 300)
        max_frames_in_cap = max(max_frames_in_cap, n_frames)

        capped: list = []
        for i, frame in enumerate(iio.imiter(clip_path)):
            if i >= max_frames_in_cap:
                break  # Hard cap: trim, don't error.
            capped.append(frame)

        if not capped:
            return []

        # DAKE is optional; on any failure we keep the uniform sample below.
        dake = _try_import_dake()
        if dake is not None:
            try:
                picked = self._dake_pick(dake, np, capped, n_frames)
                if picked:
                    return picked
            except Exception as exc:  # noqa: BLE001
                log.warning("clip_aggregate_dake_failed", error=str(exc))

        return self._uniform_pick(np, capped, n_frames)

    def _read_meta(self, iio: Any, clip_path: str) -> dict:
        """Best-effort fps probe; returns zeros when metadata is absent."""
        try:
            meta = iio.immeta(clip_path, plugin="pyav")
        except Exception:  # noqa: BLE001 — metadata is advisory only.
            try:
                meta = iio.immeta(clip_path)
            except Exception:  # noqa: BLE001
                meta = {}
        return {"fps": float(meta.get("fps", 0.0) or 0.0)}

    @staticmethod
    def _uniform_pick(np: Any, frames: list, n_frames: int) -> list:
        """Pick up to ``n_frames`` frames evenly spaced across ``frames``."""
        total = len(frames)
        k = min(n_frames, total)
        if k <= 0:
            return []
        idxs = np.linspace(0, total - 1, num=k).round().astype(int)
        seen: set[int] = set()
        out: list = []
        for idx in idxs:
            j = int(idx)
            if j not in seen:
                seen.add(j)
                out.append(frames[j])
        return out

    @staticmethod
    def _dake_pick(dake: Any, np: Any, frames: list, n_frames: int) -> list:
        """DAKE peak-pick on JPEG byte-length variance, capped to ``n_frames``."""
        find_peaks = getattr(dake, "_find_peak_indices", None)
        if find_peaks is None:
            return []

        from io import BytesIO

        from PIL import Image

        sizes: list[int] = []
        for frame in frames:
            buf = BytesIO()
            Image.fromarray(np.asarray(frame, dtype=np.uint8)).save(buf, format="JPEG", quality=85)
            sizes.append(buf.getbuffer().nbytes)

        sizes_arr = np.asarray(sizes, dtype=np.int64)
        peak_idx = find_peaks(sizes_arr, 2.0, 10)
        peak_idx = [int(i) for i in peak_idx if 0 <= int(i) < len(frames)]
        if not peak_idx:
            return []

        # Evenly thin peaks down to n_frames when DAKE returns more than we want.
        if len(peak_idx) > n_frames:
            sel = np.linspace(0, len(peak_idx) - 1, num=n_frames).round().astype(int)
            peak_idx = [peak_idx[int(s)] for s in sel]

        return [frames[i] for i in peak_idx]
