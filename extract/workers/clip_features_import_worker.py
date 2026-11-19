"""BTC CLIP features (.npy) -> Parquet import worker (Path A, batch 1).

Converts a per-video BTC CLIP feature matrix (float16, dim 512) into our
canonical Parquet shard with global_id keys ready for Milvus migration.

Per Workflow #3 verification: BTC features are openai/clip-vit-base-patch32,
float16, shape (n_keyframes, 512). We preserve dtype to avoid silent precision
inflation; downstream migration may cast to float32 if Milvus index requires.

global_id is the canonical ``video_id_<frame_idx:08d>`` join key. When a
map-keyframes CSV is supplied, frame_idx comes from BTC's CSV (the value
Codabench scores against). Without the CSV we fall back to keyframe_seq as a
surrogate and log a loud warning — the resulting Parquet will NOT join with
PE-Core / OCR / caption stores.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from app.core.logger import get_logger
from extract.common.global_id import make_global_id

_EXPECTED_DIM = 512
_logger = get_logger(__name__)


def _load_seq_to_frame_idx(csv_path: Path) -> dict[int, int]:
    """Read BTC map-keyframes CSV → {keyframe_seq: frame_idx}."""
    df = pd.read_csv(csv_path)
    expected = {"n", "pts_time", "fps", "frame_idx"}
    if set(df.columns) != expected:
        raise ValueError(
            f"map-keyframes CSV missing required columns: "
            f"{sorted(set(df.columns))} (expected {sorted(expected)})"
        )
    return {int(row.n): int(row.frame_idx) for row in df.itertuples(index=False)}


def import_clip_features(
    video_id: str,
    npy_path: Path,
    output_path: Path,
    map_keyframes_csv: Path | None = None,
) -> dict:
    """Import a single BTC CLIP .npy into a per-video Parquet shard.

    Args:
        video_id: Canonical video id (e.g. "L21_V001").
        npy_path: Path to BTC <video_id>.npy file (float16, (n, 512)).
        output_path: Parquet destination. Skipped if already exists.
        map_keyframes_csv: Optional BTC map-keyframes CSV to resolve
            frame_idx for the canonical global_id. If omitted, keyframe_seq
            is used as a surrogate and a loud warning is logged (the shard
            will NOT join cross-store).

    Returns:
        Stats dict::

            {
              "video_id":           "L21_V001",
              "n_rows":             307,
              "dim":                512,
              "dtype":              "float16",
              "output_size_bytes":  <int>,
              "skipped":            False,
            }

    Raises:
        FileNotFoundError: if npy_path missing.
        ValueError: if array shape/dtype unexpected.

    Example:
        >>> import_clip_features(
        ...     "L21_V001",
        ...     Path("DATA AIC 2025/.../clip-features-32/L21_V001.npy"),
        ...     Path("/tmp/L21_V001.parquet"),
        ... )
        {'video_id': 'L21_V001', 'n_rows': 307, 'dim': 512, ...}
    """
    npy_path = Path(npy_path)
    output_path = Path(output_path)

    if not npy_path.exists():
        raise FileNotFoundError(f"CLIP .npy not found: {npy_path}")

    # Idempotent: skip if output already present and non-empty.
    if output_path.exists() and output_path.stat().st_size > 0:
        # Best-effort stats from existing file.
        df_existing = pd.read_parquet(output_path)
        return {
            "video_id": video_id,
            "n_rows": int(len(df_existing)),
            "dim": _EXPECTED_DIM,
            "dtype": "float16",
            "output_size_bytes": output_path.stat().st_size,
            "skipped": True,
        }

    arr = np.load(npy_path)
    if arr.ndim != 2 or arr.shape[1] != _EXPECTED_DIM:
        raise ValueError(
            f"Unexpected CLIP feature shape for {video_id}: {arr.shape} "
            f"(expected (n, {_EXPECTED_DIM}))"
        )
    if arr.dtype != np.float16:
        raise ValueError(
            f"Unexpected CLIP feature dtype for {video_id}: {arr.dtype} "
            f"(expected float16)"
        )

    n_rows = int(arr.shape[0])
    keyframe_seq = list(range(1, n_rows + 1))

    if map_keyframes_csv is not None:
        seq_to_fi = _load_seq_to_frame_idx(Path(map_keyframes_csv))
        try:
            frame_indices = [seq_to_fi[s] for s in keyframe_seq]
        except KeyError as e:
            raise ValueError(
                f"{video_id}: keyframe_seq {e.args[0]} missing from "
                f"map-keyframes CSV {map_keyframes_csv}"
            ) from e
    else:
        _logger.warning(
            "import_clip_features(%s): no map_keyframes_csv supplied; "
            "using keyframe_seq as frame_idx surrogate — cross-store joins "
            "WILL NOT match real PE-Core / OCR / caption rows.",
            video_id,
        )
        frame_indices = list(keyframe_seq)

    global_ids = [make_global_id(video_id, fi) for fi in frame_indices]
    # Per-row embedding as list[float] keeps Parquet schema portable. dtype
    # remains float16 inside each list (pyarrow preserves it as float16 list).
    embeddings = [row.tolist() for row in arr]

    df = pd.DataFrame(
        {
            "global_id": global_ids,
            "video_id": [video_id] * n_rows,
            "keyframe_seq": keyframe_seq,
            "frame_idx": frame_indices,
            "embedding": embeddings,
        }
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Compression keeps shard small; index columns kept default.
    df.to_parquet(output_path, engine="pyarrow", compression="snappy", index=False)

    return {
        "video_id": video_id,
        "n_rows": n_rows,
        "dim": _EXPECTED_DIM,
        "dtype": str(arr.dtype),
        "output_size_bytes": output_path.stat().st_size,
        "skipped": False,
    }
