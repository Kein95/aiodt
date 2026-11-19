"""YOLO12 object detection worker (Path B / Mode B — batches WITHOUT BTC OIV4).

Runs Ultralytics YOLO12 on every keyframe JPG and emits one JSONL record per
keyframe with raw COCO-80 detections:

    {global_id, video_id, frame_idx, detections:
        [{label_coco (str), class_id (int), score, bbox_ymin, bbox_xmin,
          bbox_ymax, bbox_xmax}]}

bbox is normalized [0,1] and re-ordered to (ymin, xmin, ymax, xmax) to match
the BTC OIV4 convention (oiv4_import_worker). The downstream bridge
``coco_to_oiv4_worker`` converts records to the canonical objects schema for
the ES lexical channel — this worker stays pure-detection so it is swappable.

Model is cached process-wide (one load per Colab session, not per video).
Idempotent: skip when output exists and is non-empty.
"""
from __future__ import annotations

import json
from pathlib import Path

from extract.common.global_id import make_global_id

_MODEL = None
_MODEL_NAME = None


def _parse_frame_idx(jpg_path: Path) -> int:
    """Parse 8-digit zero-padded frame index from filename stem."""
    return int(jpg_path.stem)


def _get_model(model_name: str, device: str):
    """Load + cache the Ultralytics model process-wide."""
    global _MODEL, _MODEL_NAME
    if _MODEL is None or _MODEL_NAME != model_name:
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as e:
            raise ImportError(
                "ultralytics not installed. Install: pip install ultralytics"
            ) from e
        _MODEL = YOLO(model_name)
        _MODEL.to(device)
        _MODEL_NAME = model_name
    return _MODEL


def _normalize_result(result, top_k: int) -> list[dict]:
    """Convert one Ultralytics Result → list of detection dicts (top_k by score).

    bboxes use xyxyn (normalized) re-ordered to OIV4 (ymin, xmin, ymax, xmax).
    """
    boxes = getattr(result, "boxes", None)
    if boxes is None or boxes.cls is None or len(boxes.cls) == 0:
        return []
    names = result.names  # {class_id: coco_name}
    out: list[dict] = []
    cls_list = boxes.cls.tolist()
    conf_list = boxes.conf.tolist()
    xyxyn_list = boxes.xyxyn.tolist()
    for cls_f, conf, (x1, y1, x2, y2) in zip(cls_list, conf_list, xyxyn_list):
        class_id = int(cls_f)
        out.append(
            {
                "label_coco": str(names.get(class_id, str(class_id))),
                "class_id": class_id,
                "score": float(conf),
                "bbox_ymin": float(y1),
                "bbox_xmin": float(x1),
                "bbox_ymax": float(y2),
                "bbox_xmax": float(x2),
            }
        )
    out.sort(key=lambda d: d["score"], reverse=True)
    return out[:top_k]


def detect_objects(
    keyframe_dir: Path,
    output_jsonl: Path,
    model_name: str = "yolo12m.pt",
    conf: float = 0.4,
    top_k: int = 20,
    device: str = "cuda",
    batch_size: int = 16,
) -> dict:
    """Run YOLO12 on every JPG in keyframe_dir → raw COCO detections JSONL.

    Args:
        keyframe_dir: Directory of {frame_idx:08d}.jpg keyframes.
            video_id derived from keyframe_dir.name.
        output_jsonl: Destination .jsonl (one record per keyframe).
        model_name: Ultralytics weight id (yolo12m.pt per SPEC §4 Mode B).
        conf: Confidence threshold (SPEC: 0.4).
        top_k: Keep top-K detections per frame by score (SPEC: 20).
        device: "cuda" or "cpu".
        batch_size: Images per forward pass.

    Returns:
        dict: {video_id, n_keyframes, n_with_objects, total_detections}.

    Raises:
        ImportError: ultralytics not installed.
        FileNotFoundError: keyframe_dir missing or empty.
    """
    keyframe_dir = Path(keyframe_dir)
    output_jsonl = Path(output_jsonl)
    if not keyframe_dir.exists():
        raise FileNotFoundError(f"Keyframe dir not found: {keyframe_dir}")

    if output_jsonl.exists() and output_jsonl.stat().st_size > 0:
        n = sum(1 for _ in output_jsonl.open("r", encoding="utf-8"))
        return {
            "video_id": keyframe_dir.name,
            "n_keyframes": n,
            "n_with_objects": -1,
            "total_detections": -1,
            "skipped": True,
        }

    jpgs = sorted(keyframe_dir.glob("*.jpg"), key=_parse_frame_idx)
    if not jpgs:
        raise FileNotFoundError(f"No .jpg files under {keyframe_dir}")

    model = _get_model(model_name, device)
    video_id = keyframe_dir.name
    n_with_objects = 0
    total = 0
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    with output_jsonl.open("w", encoding="utf-8") as fh:
        for start in range(0, len(jpgs), batch_size):
            chunk = jpgs[start : start + batch_size]
            results = model.predict(
                [str(p) for p in chunk], conf=conf, verbose=False, device=device
            )
            for jpg, result in zip(chunk, results):
                frame_idx = _parse_frame_idx(jpg)
                detections = _normalize_result(result, top_k)
                if detections:
                    n_with_objects += 1
                    total += len(detections)
                rec = {
                    "global_id": make_global_id(video_id, frame_idx),
                    "video_id": video_id,
                    "frame_idx": frame_idx,
                    "detections": detections,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "video_id": video_id,
        "n_keyframes": len(jpgs),
        "n_with_objects": n_with_objects,
        "total_detections": total,
        "skipped": False,
    }
