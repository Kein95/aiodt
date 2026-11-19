"""In-memory PE-Core (1280-d) index — the CLIP local index at higher dim.

Loads ``pe-core-features/{video_id}.npy`` (1280-d, one row per keyframe in
seq order) joined with the SAME ``map-keyframes`` csvs the CLIP corpus uses.
Row i of a video's matrix is its i-th keyframe (the on-disk ``(i+1).jpg``),
aligned to csv row i → ``(frame_idx, pts_time)`` — identical alignment to the
CLIP path, so :class:`LocalClipDenseSearcher` / :class:`LocalPtsRepository` /
:class:`LocalKeyframeUrlRepository` are reused unchanged (they only touch
``matrix`` / ``rows`` / the (vid,frame) maps, all dimension-agnostic).

The query encoder is the production :class:`VisualEncoder` (open_clip PE-Core,
CPU) — text + image embeddings land in the SAME 1280-d joint space as these
keyframe features, so cosine search is meaningful. This exists to measure
whether PE-Core breaks the CLIP-B/32 recall ceiling on the local set.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.repository.local_clip_repository import (
    _DATA,
    _SOURCES,
    ClipCorpus,
    _video_has_images,
)

def _resolve_pe_feats() -> "Path":
    """PE-Core feature dir (one .npy/video). Order: env ``PE_CORE_FEATURES_DIR`` →
    ``<corpus root>/pe-core-features`` → the first ``*/pe-core-features`` found under the
    corpus root (so a pull that landed in a subfolder — e.g. ``chay demo/`` — still works).
    Falls back to the canonical path so the error names the expected location.

    The corpus root is ``_DATA``, i.e. whatever ``resolve_data_dir()`` picks — ``DATA AIC
    2026`` for the L21-L30 round. This docstring used to name ``DATA AIC 2025`` outright,
    which stopped being true when the corpus split on 2026-08-04."""
    import os
    from pathlib import Path
    env = os.environ.get("PE_CORE_FEATURES_DIR")
    if env:
        return Path(env)
    canonical = _DATA / "pe-core-features"
    if canonical.is_dir():
        return canonical
    for c in sorted(_DATA.glob("*/pe-core-features")):
        if c.is_dir():
            return c
    return canonical


# PE-Core image features (one .npy per video) produced by the Colab GPU extract.
_PE_FEATS = _resolve_pe_feats()
# Reuse the CLIP corpus' map-keyframes dirs (frame_idx/pts source) — features
# differ, the keyframe timing metadata is the same BTC artifact.
_MK_DIRS: tuple = tuple(mk_dir for _feat_dir, mk_dir in _SOURCES)


class PeCoreCorpus(ClipCorpus):
    """:class:`ClipCorpus` variant whose features come from ``pe-core-features/`` (1280-d)."""

    def _feature_dirs(self):
        return [_PE_FEATS]

    def _iter_sources(self, group: str, require_images: bool):
        """Yield ``(video_id, feature_matrix, frame_idx_list, pts_list)`` per video."""
        # "all"/"*"/"" → every video with local images; else one group (e.g. L21).
        pattern = "*.npy" if group.strip().lower() in ("all", "*", "") else f"{group}_*.npy"
        for npy in sorted(_PE_FEATS.glob(pattern)):
            vid = npy.stem
            if require_images and not _video_has_images(vid):
                continue
            mk = next((d / f"{vid}.csv" for d in _MK_DIRS if (d / f"{vid}.csv").exists()), None)
            if mk is None:
                continue
            arr = np.load(npy).astype(np.float32)
            df = pd.read_csv(mk)
            yield vid, arr, df["frame_idx"].tolist(), df["pts_time"].tolist()
