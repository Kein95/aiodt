"""PaddleOCR Vietnamese OCR worker (per-keyframe).

For each JPG under keyframe_dir, runs PaddleOCR with lang='vi', filters items by
confidence, and emits one JSONL record per keyframe:
    {global_id, video_id, frame_idx, text_concat, items: [{bbox, text, conf}]}

global_id is the canonical ``video_id_<frame_idx:08d>`` join key (same scheme as
pe_core_worker, caption_worker — see extract.common.global_id).

PaddleOCR 3.x (PP-OCRv5) is the validated target: ``lang='vi'`` selects the Latin
recogniser that covers Vietnamese, and ``enable_mkldnn=False`` dodges a
paddlepaddle 3.x oneDNN+PIR crash (ConvertPirAttribute2RuntimeAttribute). Both the
3.x ``.predict()`` and legacy 2.x ``.ocr()`` result shapes are parsed so the worker
runs on either install. Diacritics dropped by PaddleOCR are restored downstream by
nano_tc_ocr_correct_worker (validated CER 0.058 vs 0.130 raw on broadcast tickers).
"""
from __future__ import annotations

import json
from pathlib import Path

from extract.common.global_id import make_global_id


def _parse_frame_idx(jpg_path: Path) -> int:
    """Parse 8-digit zero-padded frame index from filename stem."""
    return int(jpg_path.stem)


def _format_global_id(video_id: str, frame_idx: int) -> str:
    """Thin wrapper kept so tests can assert this worker uses make_global_id."""
    return make_global_id(video_id, frame_idx)


# Process-wide OCR engine cache — PaddleOCR init re-loads det+rec weights.
_OCR_ENGINE = None


def _build_paddle_ocr():
    """Construct (and cache) PaddleOCR forced onto CPU, preferring 3.x, falling back to 2.x."""
    global _OCR_ENGINE
    if _OCR_ENGINE is not None:
        return _OCR_ENGINE

    # Force CPU at the API level. The pinned paddlepaddle-gpu 2.6 bundles a cuDNN that mismatches
    # Colab's runtime, so ANY paddle GPU op throws CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH — and
    # that error POISONS the process-wide CUDA context, so every later torch GPU op (PhoWhisper
    # ASR, PE-Core embed) then dies with "illegal memory access". So paddle must never touch the
    # GPU. On the pinned PaddleOCR 2.7.3, device="cpu" is silently absorbed into **kwargs while
    # use_gpu stays True (the real GPU switch) — so pass use_gpu=False UNCONDITIONALLY. (3.x also
    # accepts device="cpu"; the extra kwargs are harmless no-ops on whichever version loads.)
    from paddleocr import PaddleOCR  # type: ignore

    try:  # PaddleOCR 3.x (PP-OCRv5) — tolerates the 2.x use_gpu kwarg via its kwargs bag
        _OCR_ENGINE = PaddleOCR(
            lang="vi",
            use_gpu=False,
            device="cpu",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            enable_mkldnn=False,  # paddlepaddle 3.x oneDNN+PIR crash workaround
        )
    except (TypeError, ValueError):  # PaddleOCR 2.x strict signature
        _OCR_ENGINE = PaddleOCR(use_angle_cls=True, lang="vi", show_log=False, use_gpu=False)
    return _OCR_ENGINE


def _normalize_items_v3(predict_result, conf_threshold: float) -> list[dict]:
    """Parse a PaddleOCR 3.x ``.predict()`` result into {bbox, text, conf} dicts."""
    out: list[dict] = []
    for res in predict_result or []:
        data = res.json if hasattr(res, "json") else res
        if isinstance(data, dict):
            data = data.get("res", data)
        if not isinstance(data, dict):
            continue
        texts = data.get("rec_texts", [])
        scores = data.get("rec_scores", [])
        polys = data.get("rec_polys", data.get("dt_polys", []))
        for i, text in enumerate(texts):
            conf = float(scores[i]) if i < len(scores) else 1.0
            if conf < conf_threshold:
                continue
            poly = polys[i] if i < len(polys) else []
            bbox = [[float(x), float(y)] for x, y in poly] if len(poly) else []
            out.append({"bbox": bbox, "text": str(text), "conf": conf})
    return out


def _normalize_items(raw_result, conf_threshold: float) -> list[dict]:
    """Parse a legacy PaddleOCR 2.x ``.ocr()`` result: [[ [bbox, (text, conf)], ... ]]."""
    out: list[dict] = []
    if not raw_result:
        return out
    page = raw_result[0] if isinstance(raw_result[0], list) else raw_result
    for item in page or []:
        try:
            bbox_pts, (text, conf) = item
            conf_f = float(conf)
            if conf_f < conf_threshold:
                continue
            bbox = [[float(x), float(y)] for x, y in bbox_pts]
            out.append({"bbox": bbox, "text": str(text), "conf": conf_f})
        except (ValueError, TypeError):
            continue
    return out


def _ocr_one(ocr, jpg: Path, conf_threshold: float) -> list[dict]:
    """OCR a single image, parsing whichever result shape the install returns."""
    predict = getattr(ocr, "predict", None)
    if predict is not None:
        try:
            return _normalize_items_v3(predict(str(jpg)), conf_threshold)
        except Exception:  # noqa: BLE001 — 3.x path unavailable → 2.x fallback below
            pass
    return _normalize_items(ocr.ocr(str(jpg)), conf_threshold)


def ocr_keyframes(
    keyframe_dir: Path,
    output_jsonl: Path,
    conf_threshold: float = 0.5,
) -> dict:
    """Run PaddleOCR on every JPG in keyframe_dir.

    Args:
        keyframe_dir: Directory of {frame_idx:08d}.jpg keyframes.
            video_id derived from keyframe_dir.name.
        output_jsonl: Destination .jsonl (one record per keyframe).
        conf_threshold: Drop OCR items below this confidence.

    Returns:
        dict with keys: video_id, n_keyframes, n_with_text, total_items.

    Raises:
        ImportError: paddleocr not installed.
        FileNotFoundError: keyframe_dir missing or empty.
    """
    keyframe_dir = Path(keyframe_dir)
    output_jsonl = Path(output_jsonl)
    if not keyframe_dir.exists():
        raise FileNotFoundError(f"Keyframe dir not found: {keyframe_dir}")

    if output_jsonl.exists():
        n = sum(1 for _ in output_jsonl.open("r", encoding="utf-8"))
        return {"video_id": keyframe_dir.name, "n_keyframes": n, "n_with_text": -1, "total_items": -1}

    jpgs = sorted(keyframe_dir.glob("*.jpg"), key=_parse_frame_idx)
    if not jpgs:
        raise FileNotFoundError(f"No .jpg files under {keyframe_dir}")

    try:
        ocr = _build_paddle_ocr()
    except ImportError as e:
        raise ImportError("paddleocr not installed. Install: pip install paddleocr paddlepaddle") from e

    video_id = keyframe_dir.name
    n_with_text = 0
    total_items = 0
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    with output_jsonl.open("w", encoding="utf-8") as f:
        for jpg in jpgs:
            frame_idx = _parse_frame_idx(jpg)
            items = _ocr_one(ocr, jpg, conf_threshold)
            if items:
                n_with_text += 1
                total_items += len(items)
            rec = {
                "global_id": _format_global_id(video_id, frame_idx),
                "video_id": video_id,
                "frame_idx": frame_idx,
                "text_concat": " ".join(it["text"] for it in items),
                "items": items,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "video_id": video_id,
        "n_keyframes": len(jpgs),
        "n_with_text": n_with_text,
        "total_items": total_items,
    }
