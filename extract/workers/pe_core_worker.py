"""PE-Core-bigG-14-448 visual embedding worker (Path B upgrade).

Loads PE-Core-bigG-14-448 (1280-d) via OpenCLIP's hf-hub:
    pretrained='hf-hub:timm/PE-Core-bigG-14-448'

Embeds a directory of keyframe JPGs (named {frame_idx:08d}.jpg) and writes
a Parquet table with columns: global_id, video_id, keyframe_seq, frame_idx,
embedding. Both keyframe_seq (1-based per-video order) and frame_idx
(original video frame index parsed from JPG name) are emitted; frame_idx is
the Codabench join key.
"""
from __future__ import annotations

import time
from pathlib import Path

from extract.common.global_id import make_global_id

# Process-wide model cache: PE-Core-bigG is ~2 GB — load once per Colab
# session, not once per video (10-video pilot would otherwise reload 10×).
_MODEL_CACHE: dict[str, tuple] = {}


def _get_model_and_preprocess(device: str):
    """Load + cache (model, preprocess) keyed by device.

    pretrained='meta' is the open_clip registry tag validated in the Colab
    notebook (Tier C); hf-hub fallback kept for older registry snapshots.
    """
    if device not in _MODEL_CACHE:
        import open_clip  # type: ignore

        try:
            model, _, preprocess = open_clip.create_model_and_transforms(
                "PE-Core-bigG-14-448", pretrained="meta"
            )
        except (RuntimeError, KeyError, FileNotFoundError):
            model, _, preprocess = open_clip.create_model_and_transforms(
                "PE-Core-bigG-14-448",
                pretrained="hf-hub:timm/PE-Core-bigG-14-448",
            )
        model = model.to(device)
        model.eval()
        _MODEL_CACHE[device] = (model, preprocess)
    return _MODEL_CACHE[device]


def _parse_frame_idx(jpg_path: Path) -> int:
    """Parse 8-digit zero-padded frame index from filename stem."""
    return int(jpg_path.stem)


def _format_global_id(video_id: str, frame_idx: int) -> str:
    """Thin wrapper kept so tests can assert this worker uses make_global_id."""
    return make_global_id(video_id, frame_idx)


def embed_keyframes(
    keyframe_dir: Path,
    output_parquet: Path,
    batch_size: int = 32,
    device: str = "cuda",
) -> dict:
    """Embed all JPGs in keyframe_dir with PE-Core-bigG-14-448.

    Args:
        keyframe_dir: Directory of {frame_idx:08d}.jpg keyframes.
            video_id is taken from keyframe_dir.name.
        output_parquet: Destination .parquet file. Skipped if exists.
        batch_size: Image batch size for the visual encoder.
        device: Torch device string ("cuda" or "cpu").

    Returns:
        dict with keys: video_id, n_keyframes, dim, embed_seconds.

    Raises:
        ImportError: open_clip / torch / PIL / pyarrow missing.
        FileNotFoundError: keyframe_dir missing or empty.
    """
    keyframe_dir = Path(keyframe_dir)
    output_parquet = Path(output_parquet)
    if not keyframe_dir.exists():
        raise FileNotFoundError(f"Keyframe dir not found: {keyframe_dir}")

    if output_parquet.exists():
        # Idempotent re-entry: cheap read of row count for the summary.
        try:
            import pyarrow.parquet as pq  # type: ignore
            n = pq.read_metadata(str(output_parquet)).num_rows
        except Exception:
            n = -1
        return {
            "video_id": keyframe_dir.name,
            "n_keyframes": int(n),
            "dim": 1280,
            "embed_seconds": 0.0,
        }

    jpgs = sorted(keyframe_dir.glob("*.jpg"), key=_parse_frame_idx)
    if not jpgs:
        raise FileNotFoundError(f"No .jpg files under {keyframe_dir}")

    # Lazy imports.
    try:
        import numpy as np  # type: ignore
        import open_clip  # type: ignore
        import pyarrow as pa  # type: ignore
        import pyarrow.parquet as pq  # type: ignore
        import torch  # type: ignore
        from PIL import Image  # type: ignore
    except ImportError as e:
        raise ImportError(
            "PE-Core deps missing. Install: pip install open_clip_torch torch pyarrow pillow"
        ) from e

    model, preprocess = _get_model_and_preprocess(device)

    video_id = keyframe_dir.name
    embeddings: list = []
    frame_indices: list[int] = []
    t0 = time.perf_counter()

    with torch.inference_mode():
        for start in range(0, len(jpgs), batch_size):
            chunk = jpgs[start : start + batch_size]
            imgs = [preprocess(Image.open(p).convert("RGB")) for p in chunk]
            batch = torch.stack(imgs).to(device)
            feats = model.encode_image(batch)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            embeddings.append(feats.float().cpu().numpy())
            frame_indices.extend(_parse_frame_idx(p) for p in chunk)

    emb_arr = np.concatenate(embeddings, axis=0).astype(np.float32)
    n_keyframes = int(emb_arr.shape[0])
    dim = int(emb_arr.shape[1])

    # Canonical global_id = "{video_id}_{frame_idx:08d}" — frame_idx is the
    # ORIGINAL video frame index (parsed from JPG name), matching the
    # Codabench scoring key. keyframe_seq is the 1-based per-video order in
    # which we selected the keyframe.
    global_ids = [_format_global_id(video_id, fi) for fi in frame_indices]
    keyframe_seq = list(range(1, n_keyframes + 1))
    table = pa.table(
        {
            "global_id": global_ids,
            "video_id": [video_id] * n_keyframes,
            "keyframe_seq": keyframe_seq,
            "frame_idx": frame_indices,
            "embedding": [row.tolist() for row in emb_arr],
        }
    )
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, str(output_parquet))

    return {
        "video_id": video_id,
        "n_keyframes": n_keyframes,
        "dim": dim,
        "embed_seconds": float(time.perf_counter() - t0),
    }
