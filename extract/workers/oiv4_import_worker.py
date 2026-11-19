"""BTC OIV4 object-detection (per-frame JSON) -> JSONL import worker.

Per Workflow #3 finding (CRITICAL): every numeric value in BTC OIV4 JSONs is
stored as a *string*. Casting MUST be explicit and fail-loud — silent string
comparisons against thresholds would silently keep zero detections.

We emit one JSONL line per keyframe with top-N detections by score, ready for
Elasticsearch bulk ingest as the lexical/object channel.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from app.core.logger import get_logger
from extract.common.global_id import make_global_id

_TOP_N = 20  # SPEC §4: keep top 20 detections per frame for ES lexical channel.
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


def _cast_detections(payload: dict, score_threshold: float) -> list[dict]:
    """Cast string-typed BTC fields, filter by score, sort desc, truncate top-N.

    Raises:
        ValueError: if list lengths disagree (shape inconsistency = corrupt JSON).
    """
    scores = payload.get("detection_scores", []) or []
    mids = payload.get("detection_class_names", []) or []
    entities = payload.get("detection_class_entities", []) or []
    boxes = payload.get("detection_boxes", []) or []
    labels = payload.get("detection_class_labels", []) or []

    lengths = {len(scores), len(mids), len(entities), len(boxes), len(labels)}
    if len(lengths) != 1:
        raise ValueError(
            f"OIV4 list length mismatch: scores={len(scores)} mids={len(mids)} "
            f"entities={len(entities)} boxes={len(boxes)} labels={len(labels)}"
        )

    out: list[dict] = []
    for s, mid, ent, box, lab in zip(scores, mids, entities, boxes, labels):
        score = float(s)
        if score < score_threshold:
            continue
        # box is [ymin, xmin, ymax, xmax] normalized; values are strings.
        if len(box) != 4:
            raise ValueError(f"OIV4 bbox not 4-tuple: {box}")
        out.append(
            {
                "score": score,
                "class_mid": str(mid),
                "class_entity": str(ent),
                "bbox_ymin": float(box[0]),
                "bbox_xmin": float(box[1]),
                "bbox_ymax": float(box[2]),
                "bbox_xmax": float(box[3]),
                "label": int(lab),
            }
        )

    out.sort(key=lambda d: d["score"], reverse=True)
    return out[:_TOP_N]


def import_oiv4(
    video_id: str,
    oiv4_dir: Path,
    output_jsonl: Path,
    score_threshold: float = 0.3,
    map_keyframes_csv: Path | None = None,
) -> dict:
    """Import per-video OIV4 detections into a single JSONL shard.

    Args:
        video_id: Canonical video id (e.g. "L21_V001").
        oiv4_dir: Directory containing {NNN}.json files (1-based, zero-padded).
        output_jsonl: Destination JSONL path. Skipped if already exists.
        score_threshold: Detections with score < threshold are dropped.
        map_keyframes_csv: Optional BTC map-keyframes CSV to resolve
            frame_idx for the canonical global_id. If omitted, keyframe_seq
            (1-based per BTC filename) is used as a surrogate and a warning
            is logged.

    Returns:
        Stats dict::

            {
              "video_id":                  "L21_V001",
              "n_frames":                  307,
              "total_detections_kept":     1842,
              "avg_detections_per_frame":  6.0,
              "skipped":                   False,
            }

    Raises:
        FileNotFoundError: oiv4_dir missing or empty.
        ValueError: per-frame OIV4 schema corrupt (see _cast_detections).

    Example:
        >>> import_oiv4("L21_V001",
        ...             Path(".../objects/L21_V001"),
        ...             Path("/tmp/L21_V001_objects.jsonl"))
        {'video_id': 'L21_V001', 'n_frames': 307, ...}
    """
    oiv4_dir = Path(oiv4_dir)
    output_jsonl = Path(output_jsonl)

    if not oiv4_dir.exists():
        raise FileNotFoundError(f"OIV4 dir not found: {oiv4_dir}")

    if output_jsonl.exists() and output_jsonl.stat().st_size > 0:
        # Idempotent: tally existing JSONL for stats.
        n_frames = 0
        total = 0
        with output_jsonl.open(encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                n_frames += 1
                total += len(rec.get("objects", []))
        return {
            "video_id": video_id,
            "n_frames": n_frames,
            "total_detections_kept": total,
            "avg_detections_per_frame": (total / n_frames) if n_frames else 0.0,
            "skipped": True,
        }

    frames = sorted(oiv4_dir.glob("*.json"), key=lambda p: int(p.stem))
    if not frames:
        raise FileNotFoundError(f"No *.json frames inside OIV4 dir: {oiv4_dir}")

    if map_keyframes_csv is not None:
        seq_to_fi = _load_seq_to_frame_idx(Path(map_keyframes_csv))
    else:
        _logger.warning(
            "import_oiv4(%s): no map_keyframes_csv supplied; using "
            "keyframe_seq as frame_idx surrogate — cross-store joins WILL "
            "NOT match real PE-Core / OCR / caption rows.",
            video_id,
        )
        seq_to_fi = None

    n_frames = 0
    total_kept = 0
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as out_fh:
        for frame_path in frames:
            seq = int(frame_path.stem)  # 1-based per BTC naming.
            if seq_to_fi is not None:
                if seq not in seq_to_fi:
                    raise ValueError(
                        f"{video_id}: keyframe_seq {seq} missing from "
                        f"map-keyframes CSV {map_keyframes_csv}"
                    )
                frame_idx = seq_to_fi[seq]
            else:
                frame_idx = seq
            payload = json.loads(frame_path.read_text(encoding="utf-8"))
            objects = _cast_detections(payload, score_threshold)
            record = {
                "global_id": make_global_id(video_id, frame_idx),
                "video_id": video_id,
                "keyframe_seq": seq,
                "frame_idx": frame_idx,
                "objects": objects,
            }
            out_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            n_frames += 1
            total_kept += len(objects)

    return {
        "video_id": video_id,
        "n_frames": n_frames,
        "total_detections_kept": total_kept,
        "avg_detections_per_frame": (total_kept / n_frames) if n_frames else 0.0,
        "skipped": False,
    }
