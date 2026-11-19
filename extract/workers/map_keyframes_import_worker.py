"""BTC map-keyframes (CSV) -> keyframe_index.json import worker.

Each BTC <video_id>.csv carries the mapping `n,pts_time,fps,frame_idx`:
- n          : 1-based keyframe sequence (matches CLIP .npy row index + 1)
- pts_time   : presentation timestamp in seconds
- fps        : decode fps (uniform per video)
- frame_idx  : ORIGINAL video frame index (CRITICAL for Codabench submission)

We emit a sorted JSON list keyed by keyframe_seq for fast Mongo/ES ingestion
and validate strict monotonicity to fail-loud on corrupt CSVs.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def import_map_keyframes(
    video_id: str,
    csv_path: Path,
    output_json: Path,
) -> dict:
    """Import a single BTC map-keyframes CSV into a per-video JSON sidecar.

    Args:
        video_id: Canonical video id (e.g. "L21_V001").
        csv_path: Path to BTC <video_id>.csv (cols: n, pts_time, fps, frame_idx).
        output_json: Destination JSON path. Skipped if already exists.

    Returns:
        Stats dict::

            {
              "video_id":       "L21_V001",
              "n_rows":         307,
              "fps":            30.0,
              "frame_idx_max":  9180,
              "pts_time_max":   306.0,
              "skipped":        False,
            }

    Raises:
        FileNotFoundError: csv_path missing.
        ValueError: schema mismatch, non-contiguous n, frame_idx regression,
                    or non-uniform fps.

    Example:
        >>> import_map_keyframes("L21_V001",
        ...                      Path(".../map-keyframes/L21_V001.csv"),
        ...                      Path("/tmp/L21_V001_map.json"))
        {'video_id': 'L21_V001', 'n_rows': 307, 'fps': 30.0, ...}
    """
    csv_path = Path(csv_path)
    output_json = Path(output_json)

    if not csv_path.exists():
        raise FileNotFoundError(f"map-keyframes CSV not found: {csv_path}")

    if output_json.exists() and output_json.stat().st_size > 0:
        existing = json.loads(output_json.read_text(encoding="utf-8"))
        fps_vals = {row["fps"] for row in existing}
        return {
            "video_id": video_id,
            "n_rows": len(existing),
            "fps": next(iter(fps_vals)) if len(fps_vals) == 1 else None,
            "frame_idx_max": max((row["frame_idx"] for row in existing), default=0),
            "pts_time_max": max((row["pts_time"] for row in existing), default=0.0),
            "skipped": True,
        }

    df = pd.read_csv(csv_path)
    expected_cols = {"n", "pts_time", "fps", "frame_idx"}
    if set(df.columns) != expected_cols:
        raise ValueError(
            f"{video_id}: unexpected map-keyframes columns: {list(df.columns)} "
            f"(expected {sorted(expected_cols)})"
        )

    df = df.sort_values("n").reset_index(drop=True)
    n_rows = len(df)
    if n_rows == 0:
        raise ValueError(f"{video_id}: map-keyframes CSV is empty")

    # Validate 1-based contiguity on n.
    n_series = df["n"].astype(int)
    if int(n_series.iloc[0]) != 1 or int(n_series.iloc[-1]) != n_rows:
        raise ValueError(
            f"{video_id}: n not 1-based contiguous "
            f"(first={int(n_series.iloc[0])}, last={int(n_series.iloc[-1])}, rows={n_rows})"
        )

    # Validate monotonic-non-decreasing frame_idx.
    frame_idx_series = df["frame_idx"].astype(int)
    if not frame_idx_series.is_monotonic_increasing:
        raise ValueError(
            f"{video_id}: frame_idx not monotonic non-decreasing"
        )

    # Validate uniform fps.
    fps_unique = df["fps"].unique()
    if len(fps_unique) != 1:
        raise ValueError(
            f"{video_id}: non-uniform fps in CSV: {fps_unique.tolist()}"
        )
    fps_val = float(fps_unique[0])

    records = [
        {
            "keyframe_seq": int(row.n),
            "pts_time": float(row.pts_time),
            "fps": fps_val,
            "frame_idx": int(row.frame_idx),
        }
        for row in df.itertuples(index=False)
    ]

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(records, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    return {
        "video_id": video_id,
        "n_rows": n_rows,
        "fps": fps_val,
        "frame_idx_max": int(frame_idx_series.iloc[-1]),
        "pts_time_max": float(df["pts_time"].iloc[-1]),
        "skipped": False,
    }
