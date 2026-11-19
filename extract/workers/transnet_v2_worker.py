"""TransNetV2 scene boundary detection worker.

Decodes a video, runs TransNetV2 to predict per-frame shot-cut probabilities,
and emits scene ranges [start_frame, end_frame] (inclusive, 0-based).

Heavy deps (tensorflow + transnetv2 model weights) are lazy-imported so
this module is importable in CPU-only / unit-test environments.
"""
from __future__ import annotations

import json
from pathlib import Path


def detect_scenes(
    video_path: Path,
    output_json: Path,
    model_dir: Path | None = None,
) -> dict:
    """Run TransNetV2 scene detection on a single video.

    Args:
        video_path: Path to input mp4.
        output_json: Path to write scene JSON. Skipped if already exists.
        model_dir: Optional override path to TransNetV2 weights directory.

    Returns:
        dict with keys: video_id, n_frames, scenes (list of [start, end]).

    Raises:
        ImportError: if tensorflow / transnetv2 not installed in this env.
        FileNotFoundError: if video_path missing.
    """
    video_path = Path(video_path)
    output_json = Path(output_json)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    # Idempotent: skip work if output already present.
    if output_json.exists():
        with output_json.open("r", encoding="utf-8") as f:
            return json.load(f)

    try:
        # Lazy import: tensorflow + TransNetV2 are GPU-heavy.
        from transnetv2 import TransNetV2  # type: ignore
    except ImportError as e:
        raise ImportError(
            "transnetv2 package not installed. "
            "Install via: pip install transnetv2 tensorflow"
        ) from e

    model = TransNetV2(model_dir=str(model_dir)) if model_dir else TransNetV2()
    video_frames, single_frame_preds, all_frame_preds = model.predict_video(
        str(video_path)
    )
    scenes_arr = model.predictions_to_scenes(single_frame_preds)

    video_id = video_path.stem
    scenes = [[int(s), int(e)] for s, e in scenes_arr.tolist()]
    n_frames = int(video_frames.shape[0])

    result = {"video_id": video_id, "n_frames": n_frames, "scenes": scenes}
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
    return result
