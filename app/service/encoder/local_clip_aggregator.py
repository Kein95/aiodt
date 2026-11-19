"""VKIS clip aggregator for the no-Docker demo — decode with cv2, embed with CLIP.

The stock ClipAggregator decodes via imageio, which needs a pyav/ffmpeg backend
that isn't installed locally. cv2 (OpenCV) IS available, so this variant samples
frames with ``cv2.VideoCapture`` and embeds each with the CLIP vision tower (same
512-dim space as the index). mean+max pool — identical contract to ClipAggregator
(``{"mean", "max", "n_frames_used"}``), so the VKIS controller is unchanged.
"""
from __future__ import annotations

import os

from app.core.logger import get_logger

log = get_logger(__name__)


class LocalClipAggregator:
    """Decode a short clip with cv2, embed sampled frames, mean+max pool."""

    def __init__(self, encoder) -> None:
        self._encoder = encoder  # exposes encode_image(PIL.Image) -> list[float]

    def aggregate(self, clip_path: str, max_seconds: float = 25.0, n_frames: int = 8) -> dict:
        empty = {"mean": [], "max": [], "n_frames_used": 0}
        if not clip_path or not os.path.isfile(clip_path):
            log.error("local_clip_aggregate_missing_file", clip_path=clip_path)
            return empty
        try:
            import cv2  # noqa: PLC0415
            import numpy as np  # noqa: PLC0415
            from PIL import Image  # noqa: PLC0415
        except Exception as exc:  # noqa: BLE001
            log.error("local_clip_aggregate_import_failed", error=str(exc))
            return empty

        cap = cv2.VideoCapture(clip_path)
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            cap_frames = min(total, int(max_seconds * fps)) if total > 0 else int(max_seconds * fps)
            cap_frames = max(cap_frames, 1)
            k = min(n_frames, cap_frames)
            idxs = np.linspace(0, cap_frames - 1, num=k).round().astype(int)

            vectors: list[list[float]] = []
            for idx in idxs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                try:
                    vec = self._encoder.encode_image(Image.fromarray(rgb))
                    if vec:
                        vectors.append(vec)
                except Exception as exc:  # noqa: BLE001 — skip a bad frame
                    log.warning("local_clip_aggregate_frame_failed", error=str(exc))
        finally:
            cap.release()

        if not vectors:
            log.warning("local_clip_aggregate_no_vectors", clip_path=clip_path)
            return empty

        import numpy as np  # noqa: PLC0415

        stack = np.asarray(vectors, dtype=np.float32)
        log.info("local_clip_aggregate_ok", clip_path=clip_path, n_frames_used=len(vectors))
        return {
            "mean": stack.mean(axis=0).tolist(),
            "max": stack.max(axis=0).tolist(),
            "n_frames_used": int(stack.shape[0]),
        }
