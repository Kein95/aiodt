"""Build :class:`Shot` units from Colab-produced shot boundaries + keyframes + ASR/OCR.

PURE CONSUMER of the offline ``shots.jsonl`` artifact (TransNetV2 runs on Colab; no TF in
the app). Groups keyframes into shots, attaches spoken text by timestamp window + on-screen
text by member frame, and pools a visual representative (default max — mean loses long-shot
detail). Pure functions over plain data → fully unit-testable on a tiny fixture.
"""
from __future__ import annotations

import json
from pathlib import Path

from app.schema.shot import Shot


def load_shots_jsonl(path: str | Path) -> dict[str, list[dict]]:
    """Read shots.jsonl → {video_id: [shot_bound dicts sorted by shot_idx]}."""
    by_vid: dict[str, list[dict]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            by_vid.setdefault(r["video_id"], []).append(r)
    for shots in by_vid.values():
        shots.sort(key=lambda s: s["shot_idx"])
    return by_vid


def _pool(vectors: list[list[float]], pool: str) -> list[float]:
    import numpy as np

    arr = np.asarray(vectors, dtype=np.float32)
    v = arr.max(axis=0) if pool == "max" else arr.mean(axis=0)
    return (v / (np.linalg.norm(v) + 1e-8)).tolist()


def build_shots(
    shot_bounds: list[dict],
    keyframes: list[tuple[int, float]],
    asr_chunks: list[dict] | None = None,
    ocr_by_frame: dict[int, str] | None = None,
    embeddings: dict[int, list[float]] | None = None,
    pool: str = "max",
) -> list[Shot]:
    """Assemble Shot units for ONE video.

    Args:
        shot_bounds: dicts with video_id, shot_idx, start_frame, end_frame, start_sec, end_sec.
        keyframes: (frame_idx, pts_time) for the video's keyframes.
        asr_chunks: timestamped {t0, t1, text} (t1 may be None → treated as open).
        ocr_by_frame: frame_idx → on-screen text.
        embeddings: frame_idx → visual vector (PE-Core); pooled per shot if present.
        pool: "max" (default, keeps salient detail) or "mean".
    """
    asr_chunks = asr_chunks or []
    ocr_by_frame = ocr_by_frame or {}
    out: list[Shot] = []
    for b in sorted(shot_bounds, key=lambda s: s["shot_idx"]):
        kfs = [fi for fi, _t in keyframes if b["start_frame"] <= fi <= b["end_frame"]]
        asr = " ".join(
            c["text"]
            for c in asr_chunks
            if c.get("t0") is not None
            and c["t0"] <= b["end_sec"]
            and (c.get("t1") if c.get("t1") is not None else 1e9) >= b["start_sec"]
        ).strip()
        ocr = " ".join(ocr_by_frame.get(fi, "") for fi in kfs).strip()
        emb = None
        if embeddings:
            vecs = [embeddings[fi] for fi in kfs if fi in embeddings]
            if vecs:
                emb = _pool(vecs, pool)
        out.append(
            Shot(
                video_id=b["video_id"],
                shot_idx=b["shot_idx"],
                start_frame=b["start_frame"],
                end_frame=b["end_frame"],
                start_sec=b["start_sec"],
                end_sec=b["end_sec"],
                keyframes=kfs,
                emb=emb,
                asr=asr,
                ocr=ocr,
            )
        )
    return out
