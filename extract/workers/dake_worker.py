"""DAKE keyframe selection worker (JPEG file-size variance method, U-CESE).

Algorithm (per U-CESE paper):
    1. Decode every video frame.
    2. JPEG-encode each frame at fixed quality; measure encoded byte length.
       Scenes with high visual complexity / motion produce larger JPEGs.
    3. Detect peaks in the byte-length signal with a percentile threshold
       and a minimum inter-peak distance — these peaks are keyframes.
    4. Save selected frames as JPGs named by original frame index.

The DAKE peak-picking step is exposed as `_find_peak_indices` for unit
testing without needing video I/O.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _find_peak_indices(
    sizes: np.ndarray,
    top_pct: float,
    min_distance: int,
) -> np.ndarray:
    """Return frame indices whose JPEG byte length is a local peak.

    Args:
        sizes: 1D array of per-frame JPEG byte lengths.
        top_pct: Percentile threshold (0-100); peaks below the
            (100 - top_pct) percentile are discarded.
        min_distance: Minimum number of frames between two retained peaks.

    Returns:
        Sorted 1D np.ndarray[int] of frame indices.
    """
    if sizes.ndim != 1:
        raise ValueError(f"sizes must be 1D, got shape {sizes.shape}")
    if sizes.size == 0:
        return np.array([], dtype=np.int64)
    if top_pct <= 0 or top_pct >= 100:
        raise ValueError(f"top_pct must be in (0, 100), got {top_pct}")

    # Lazy import: scipy is heavy and not always needed.
    from scipy.signal import find_peaks

    threshold = float(np.percentile(sizes, 100.0 - top_pct))
    peaks, _ = find_peaks(sizes, height=threshold, distance=max(1, int(min_distance)))
    return np.asarray(peaks, dtype=np.int64)


def _dake_ffmpeg_fallback(
    video_path: Path,
    output_dir: Path,
    top_pct: float,
    min_distance: int,
) -> dict:
    """Decode + select via the system ffmpeg binary when cv2 yields 0 frames.

    Some videos (e.g. certain HEVC profiles) open in cv2 but decode nothing, while the
    ffmpeg binary TransNetV2 already relies on reads them fine. Extract every frame to a
    temp dir as JPG (ffmpeg = robust decoder), measure on-disk JPEG byte length per frame
    (the DAKE complexity signal), pick peaks, copy the peak frames out. RAM stays O(1) —
    frames live on temp disk, not memory; index i = 0-based frame i (matches the cv2 path).
    """
    import shutil  # noqa: PLC0415
    import subprocess  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        proc = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video_path),
             "-q:v", "2", str(tmp / "%08d.jpg")],
            capture_output=True, text=True,
        )
        frames = sorted(tmp.glob("*.jpg"))
        if not frames:
            raise RuntimeError(
                f"No frames decoded from {video_path} (cv2 AND ffmpeg failed): "
                f"{proc.stderr.strip()[:200]}"
            )
        sizes = np.asarray([f.stat().st_size for f in frames], dtype=np.int64)
        peak_idx = _find_peak_indices(sizes, top_pct=top_pct, min_distance=min_distance)
        n_written = 0
        for i in peak_idx:
            shutil.copyfile(frames[int(i)], output_dir / f"{int(i):08d}.jpg")
            n_written += 1
        return {
            "video_id": video_path.stem,
            "n_frames_decoded": int(len(frames)),
            "n_keyframes": int(n_written),
            "output_dir": str(output_dir),
        }


def dake_select(
    video_path: Path,
    output_dir: Path,
    top_pct: float = 2.0,
    min_distance: int = 10,
    jpeg_quality: int = 85,
) -> dict:
    """Run DAKE keyframe selection on a single video.

    Args:
        video_path: Path to input mp4.
        output_dir: Directory to save keyframe JPGs as
            {frame_idx:08d}.jpg.
        top_pct: Top-percentile of JPEG sizes considered peak candidates.
        min_distance: Minimum frame gap between retained peaks.
        jpeg_quality: Quality used both for measurement and final save.

    Returns:
        dict with keys: video_id, n_frames_decoded, n_keyframes, output_dir.

    Raises:
        ImportError: if cv2 not installed.
        FileNotFoundError: if video_path missing.
        RuntimeError: if no frames decoded.
    """
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Idempotent: skip if non-empty output dir exists.
    existing = list(output_dir.glob("*.jpg"))
    if existing:
        return {
            "video_id": video_path.stem,
            "n_frames_decoded": -1,
            "n_keyframes": len(existing),
            "output_dir": str(output_dir),
        }

    try:
        import cv2  # type: ignore
    except ImportError as e:
        raise ImportError(
            "opencv-python not installed. Install: pip install opencv-python"
        ) from e

    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]

    # PASS 1 — streaming: do JPEG byte-length tung frame, KHONG giu frame.
    # (Giu toan bo frame nhu ban cu = ~160GB RAM cho video K 17' 1080p → OOM-kill
    #  ke ca Colab High-RAM. 2-pass doi ~2x decode time lay RAM O(1).)
    cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise RuntimeError(f"cv2 failed to open video: {video_path}")
    sizes: list[int] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            ok2, buf = cv2.imencode(".jpg", frame, encode_params)
            # Frame encode-fail van phai chiem 1 slot de index = frame index that.
            sizes.append(int(buf.size) if ok2 else 0)
    finally:
        cap.release()

    if not sizes:
        # cv2 opened the file but decoded 0 frames (a codec its build can't handle) — fall
        # back to the system ffmpeg decoder, which TransNetV2 reads the same videos with.
        return _dake_ffmpeg_fallback(video_path, output_dir, top_pct, min_distance)

    sizes_arr = np.asarray(sizes, dtype=np.int64)
    peak_idx = _find_peak_indices(sizes_arr, top_pct=top_pct, min_distance=min_distance)
    wanted = set(int(i) for i in peak_idx)

    # PASS 2 — streaming lai, chi ghi cac peak frame; dung som sau peak cuoi.
    n_written = 0
    if wanted:
        last_wanted = max(wanted)
        cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
        if not cap.isOpened():
            raise RuntimeError(f"cv2 failed to re-open video: {video_path}")
        try:
            fi = 0
            while fi <= last_wanted:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if fi in wanted:
                    cv2.imwrite(str(output_dir / f"{fi:08d}.jpg"), frame, encode_params)
                    n_written += 1
                fi += 1
        finally:
            cap.release()

    return {
        "video_id": video_path.stem,
        "n_frames_decoded": int(len(sizes)),
        "n_keyframes": int(n_written),
        "output_dir": str(output_dir),
    }
