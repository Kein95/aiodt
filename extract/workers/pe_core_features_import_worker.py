"""Pre-extracted PE-Core features (.npy) -> Parquet import worker (Path A+).

Ingests the per-video PE-Core-bigG-14-448 matrices produced by
``modul hcmai/pe_core_extract_colab.py`` (full 2025 corpus: 1478 videos,
L+K series, float32, L2-normalized, rows in keyframe_seq order — layout
mirrors BTC clip-features-32 with dim 512→1280).

Output Parquet schema matches ``pe_core_worker.embed_keyframes`` exactly
(global_id, video_id, keyframe_seq, frame_idx, embedding) so Phase-2
migration reads import-path and extract-path shards identically.

frame_idx resolution REQUIRES the BTC map-keyframes CSV (npy rows are in
keyframe_seq order, not frame_idx). Without it we fall back to keyframe_seq
with a loud warning — same contract as clip_features_import_worker.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from app.core.logger import get_logger
from extract.common.global_id import make_global_id

_EXPECTED_DIM = 1280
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


def import_pe_core_features(
    video_id: str,
    npy_path: Path,
    output_path: Path,
    map_keyframes_csv: Path | None = None,
    expected_dim: int = _EXPECTED_DIM,
) -> dict:
    """Import one pre-extracted PE-Core .npy into a per-video Parquet shard.

    Args:
        video_id: Canonical video id (e.g. "K01_V001").
        npy_path: Path to <video_id>.npy (float32, (n, 1280), seq order).
        output_path: Parquet destination. Skipped if exists non-empty.
        map_keyframes_csv: BTC map-keyframes CSV for frame_idx resolution.
        expected_dim: Embedding dim guard (1280 for PE-Core-bigG-14-448).

    Returns:
        {"video_id", "n_rows", "dim", "dtype", "output_size_bytes", "skipped"}.

    Raises:
        FileNotFoundError: npy missing.
        ValueError: shape/dim mismatch or CSV seq gap.
    """
    npy_path = Path(npy_path)
    output_path = Path(output_path)
    if not npy_path.exists():
        raise FileNotFoundError(f"PE-Core .npy not found: {npy_path}")

    if output_path.exists() and output_path.stat().st_size > 0:
        df_existing = pd.read_parquet(output_path)
        return {
            "video_id": video_id,
            "n_rows": int(len(df_existing)),
            "dim": expected_dim,
            "dtype": "float32",
            "output_size_bytes": output_path.stat().st_size,
            "skipped": True,
        }

    arr = np.load(npy_path)
    if arr.ndim != 2 or arr.shape[1] != expected_dim:
        raise ValueError(
            f"Unexpected PE-Core shape for {video_id}: {arr.shape} "
            f"(expected (n, {expected_dim}))"
        )
    if arr.dtype not in (np.float32, np.float16):
        raise ValueError(
            f"Unexpected PE-Core dtype for {video_id}: {arr.dtype} "
            f"(expected float32/float16)"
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
            "import_pe_core_features(%s): no map_keyframes_csv — using "
            "keyframe_seq surrogate; cross-store joins WILL NOT match.",
            video_id,
        )
        frame_indices = list(keyframe_seq)

    df = pd.DataFrame(
        {
            "global_id": [make_global_id(video_id, fi) for fi in frame_indices],
            "video_id": [video_id] * n_rows,
            "keyframe_seq": keyframe_seq,
            "frame_idx": frame_indices,
            "embedding": [row.tolist() for row in arr.astype(np.float32)],
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, engine="pyarrow", compression="snappy", index=False)

    return {
        "video_id": video_id,
        "n_rows": n_rows,
        "dim": expected_dim,
        "dtype": str(arr.dtype),
        "output_size_bytes": output_path.stat().st_size,
        "skipped": False,
    }
