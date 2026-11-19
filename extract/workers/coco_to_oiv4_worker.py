"""COCO-80 → OIV4 entity bridge worker (Path B / Mode B, pure CPU).

Reads the raw YOLO12 JSONL emitted by ``yolov12_worker`` and rewrites each
detection into the canonical objects schema produced by ``oiv4_import_worker``
(Path A), so the ES `objects` index sees ONE schema regardless of source:

    {global_id, video_id, keyframe_seq?, frame_idx, objects:
        [{score, class_mid, class_entity, bbox_ymin, bbox_xmin,
          bbox_ymax, bbox_xmax, label}]}

Mapping table: ``data/artifacts/coco2oiv4.json`` (committed, 80 entries).
Missing keys fall through as Title-cased COCO labels (SPEC §4 Mode B) so a
mapping gap degrades retrieval recall for that class instead of crashing.

Differences vs BTC OIV4 (documented in SPEC implementation notes):
    class_mid is "" (YOLO has no Open Images MID), label is the COCO class id.
"""
from __future__ import annotations

import json
from pathlib import Path

_DEFAULT_MAPPING = (
    Path(__file__).resolve().parents[2] / "data" / "artifacts" / "coco2oiv4.json"
)


def load_mapping(mapping_path: Path | None = None) -> dict[str, str]:
    """Load COCO→OIV4 mapping table; drop comment keys (prefixed '_')."""
    path = Path(mapping_path) if mapping_path else _DEFAULT_MAPPING
    if not path.exists():
        raise FileNotFoundError(f"coco2oiv4 mapping not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {k: str(v) for k, v in raw.items() if not k.startswith("_")}


def map_label(coco_label: str, mapping: dict[str, str]) -> str:
    """Map one COCO label → OIV4 entity; Title-cased fall-through if missing."""
    hit = mapping.get(coco_label.strip().lower())
    if hit:
        return hit
    return coco_label.strip().capitalize()


def _convert_detection(det: dict, mapping: dict[str, str]) -> dict:
    """Convert one yolov12_worker detection → canonical objects entry."""
    return {
        "score": float(det["score"]),
        "class_mid": "",
        "class_entity": map_label(str(det.get("label_coco", "")), mapping),
        "bbox_ymin": float(det["bbox_ymin"]),
        "bbox_xmin": float(det["bbox_xmin"]),
        "bbox_ymax": float(det["bbox_ymax"]),
        "bbox_xmax": float(det["bbox_xmax"]),
        "label": int(det.get("class_id", -1)),
    }


def bridge_coco_jsonl(
    input_jsonl: Path,
    output_jsonl: Path,
    mapping_path: Path | None = None,
) -> dict:
    """Rewrite a raw YOLO JSONL into the canonical objects schema. Idempotent.

    Args:
        input_jsonl: yolov12_worker output ({global_id, video_id, frame_idx,
            detections: [...]}).
        output_jsonl: Destination canonical JSONL. Skipped if exists non-empty.
        mapping_path: Override mapping table path (default committed table).

    Returns:
        dict: {video_id, n_frames, total_objects, n_fallthrough, skipped}.

    Raises:
        FileNotFoundError: input or mapping missing.
    """
    input_jsonl = Path(input_jsonl)
    output_jsonl = Path(output_jsonl)
    if not input_jsonl.exists():
        raise FileNotFoundError(f"YOLO raw jsonl not found: {input_jsonl}")

    if output_jsonl.exists() and output_jsonl.stat().st_size > 0:
        n = sum(1 for _ in output_jsonl.open("r", encoding="utf-8"))
        return {
            "video_id": "",
            "n_frames": n,
            "total_objects": -1,
            "n_fallthrough": -1,
            "skipped": True,
        }

    mapping = load_mapping(mapping_path)
    video_id = ""
    n_frames = 0
    total_objects = 0
    n_fallthrough = 0

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with input_jsonl.open("r", encoding="utf-8") as fin, output_jsonl.open(
        "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if not video_id:
                video_id = str(rec.get("video_id", ""))
            objects = []
            for det in rec.get("detections", []):
                if str(det.get("label_coco", "")).strip().lower() not in mapping:
                    n_fallthrough += 1
                objects.append(_convert_detection(det, mapping))
            out_rec = {
                "global_id": rec["global_id"],
                "video_id": rec["video_id"],
                "frame_idx": int(rec["frame_idx"]),
                "objects": objects,
            }
            fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            n_frames += 1
            total_objects += len(objects)

    return {
        "video_id": video_id,
        "n_frames": n_frames,
        "total_objects": total_objects,
        "n_fallthrough": n_fallthrough,
        "skipped": False,
    }
