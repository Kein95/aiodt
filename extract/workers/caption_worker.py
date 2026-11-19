"""Keyframe captioning worker (caption chain = qwen3-vl-30b-a3b, api|local).

Reads keyframes JPG → base64 → caption VLM over the OpenAI-compatible caption
chain (get_caption_client: Qwen MaaS or local vLLM per vision_serving_mode) →
caption JSON. Split-role (23/07): caption uses qwen3-vl-30b-a3b; VQA/rerank use
the gemini vision chain. Output JSONL one line per keyframe; idempotent.
"""
from __future__ import annotations

import base64
import json
import re
import time
from pathlib import Path

from app.core.logger import get_logger
from app.factory.llm_factory import VN_ONLY
from extract.common.global_id import make_global_id
from extract.common.llm_client import get_caption_client
from extract.common.retry_policy import with_retry

logger = get_logger(__name__)


def _format_global_id(video_id: str, frame_idx: int) -> str:
    """Thin wrapper kept so tests can assert this worker uses make_global_id."""
    return make_global_id(video_id, frame_idx)

_PROMPT = (
    "Mô tả ngắn gọn keyframe này. Trả JSON với keys: "
    "main_subject (chủ thể chính), scene (bối cảnh), objects (mảng vật thể), "
    "actions (mảng hành động), text_visible (chữ nhìn thấy được hoặc null). "
    "Chỉ trả JSON, không thêm giải thích." + VN_ONLY
)


def _encode_image(jpg_path: Path) -> str:
    """Read JPG file and return base64-encoded string (no data URI prefix)."""
    return base64.b64encode(jpg_path.read_bytes()).decode("ascii")


def _try_parse_json(raw: str) -> dict | None:
    """Best-effort JSON parse; strip code fences; return None on failure."""
    if not raw:
        return None
    text = raw.strip()
    if text.startswith("```"):
        # Strip ```json ... ``` fences
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except (json.JSONDecodeError, ValueError):
        # Try to extract first JSON object substring
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                obj = json.loads(match.group(0))
                return obj if isinstance(obj, dict) else None
            except (json.JSONDecodeError, ValueError):
                return None
        return None


def _flatten_caption(parsed: dict | None) -> str:
    """Flatten the structured GLM caption into one VN text for the BM25 'captions'
    channel. ingest_to_stores reads the 'caption' key first, so emitting this lets a
    keyframe's scene description become searchable text→text (sidesteps modality gap).

    Joins main_subject · scene · objects · actions · text_visible, skipping empties.
    """
    if not parsed:
        return ""

    def _clean(x) -> str:
        """Strip + drop null/none sentinels (GLM may emit literal "null"/None)."""
        s = str(x).strip()
        return "" if s.lower() in ("null", "none", "") else s

    parts: list[str] = []
    for key in ("main_subject", "scene"):
        c = _clean(parsed.get(key))
        if c:
            parts.append(c)
    for key in ("objects", "actions"):
        v = parsed.get(key)
        if isinstance(v, list):
            parts.extend(c for c in (_clean(x) for x in v) if c)
        else:
            c = _clean(v)
            if c:
                parts.append(c)
    tv = _clean(parsed.get("text_visible"))
    if tv:
        parts.append(tv)
    return " ".join(parts)


@with_retry(max_attempts=3, backoff_seconds=2.0)
def _call_vision(chain: list[tuple[str, str, str]], img_b64: str) -> str:
    """Single VLM caption call over the OpenAI-compatible (base_url, key, model) chain.

    Uses the VisionClient chain (Gemini author → Qwen MaaS fallback), so a
    rate-limited/down tier fails over to the next. Wrapped in retry for transients.
    """
    from app.factory.llm_factory import _try_chain_sync

    response = _try_chain_sync(
        chain,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                    {"type": "text", "text": _PROMPT},
                ],
            }
        ],
        temperature=0.1,
    )
    return response.choices[0].message.content or ""


def _iter_keyframes(keyframe_dir: Path, max_frames_per_video: int | None) -> list[tuple[str, str, int, Path]]:
    """Walk keyframe_dir → list of (global_id, video_id, frame_idx, jpg_path).

    Two layouts supported:
      multi:  keyframe_dir/<video_id>/NNN.jpg  (batch captioning)
      flat:   keyframe_dir/NNN.jpg             (single video — Path B flow;
              video_id = keyframe_dir.name)
    ``NNN`` is the original video frame_idx. global_id is canonical
    (``video_id_<frame_idx:08d>``).
    """
    items: list[tuple[str, str, int, Path]] = []
    video_dirs = sorted(p for p in keyframe_dir.iterdir() if p.is_dir())
    if not video_dirs and any(keyframe_dir.glob("*.jpg")):
        video_dirs = [keyframe_dir]  # flat single-video layout
    for video_dir in video_dirs:
        video_id = video_dir.name
        jpgs = sorted(video_dir.glob("*.jpg"))
        if max_frames_per_video is not None:
            jpgs = jpgs[:max_frames_per_video]
        for jpg in jpgs:
            try:
                n = int(jpg.stem)
            except ValueError:
                logger.warning("Skip non-numeric keyframe filename: %s", jpg)
                continue
            global_id = _format_global_id(video_id, n)
            items.append((global_id, video_id, n, jpg))
    return items


def caption_keyframes(
    keyframe_dir: Path,
    output_jsonl: Path,
    max_frames_per_video: int | None = None,
    rate_limit_per_sec: float = 2.0,
) -> dict:
    """Caption all keyframes under keyframe_dir → JSONL. Idempotent.

    Expects <video_id>/<n>.jpg layout. Returns counts dict.
    """
    output_jsonl = Path(output_jsonl)
    keyframe_dir = Path(keyframe_dir)
    if output_jsonl.exists():
        logger.info("Output exists, skipping: %s", output_jsonl)
        return {"skipped": True, "output": str(output_jsonl)}

    client = get_caption_client()  # qwen3-vl-30b-a3b caption chain (api|local); fail-fast on missing key
    items = _iter_keyframes(keyframe_dir, max_frames_per_video)
    total = len(items)
    logger.info("Captioning %d keyframes → %s", total, output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    min_interval = 1.0 / rate_limit_per_sec if rate_limit_per_sec > 0 else 0.0
    parsed_ok = parse_fail = processed = 0
    last_call_ts = 0.0

    with output_jsonl.open("w", encoding="utf-8") as fh:
        for global_id, video_id, frame_idx, jpg_path in items:
            elapsed = time.monotonic() - last_call_ts
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)
            try:
                raw = _call_vision(client.chain, _encode_image(jpg_path))
            except Exception as exc:  # noqa: BLE001
                logger.exception("GLM caption failed for %s: %s", global_id, exc)
                raw = ""
            last_call_ts = time.monotonic()
            parsed = _try_parse_json(raw)
            if parsed is not None:
                parsed_ok += 1
            elif raw:
                parse_fail += 1
            fh.write(json.dumps({
                "global_id": global_id, "video_id": video_id, "frame_idx": frame_idx,
                "caption": _flatten_caption(parsed),  # flat text → ingest 'captions' BM25 channel
                "caption_raw": raw, "caption_parsed": parsed,
            }, ensure_ascii=False) + "\n")
            processed += 1

    return {
        "skipped": False, "total": total, "processed": processed,
        "parsed_ok": parsed_ok, "parse_fail": parse_fail, "output": str(output_jsonl),
    }
