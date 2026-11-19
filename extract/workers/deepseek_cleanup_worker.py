"""DeepSeek text cleanup worker for ASR transcripts + OCR text.

Modes:
- "asr": full per-video transcript → Vietnamese tone/spelling correction.
- "ocr": per-frame OCR text_concat → noise removal + VN cleanup.

Per SPEC v1.6+: text tasks run the unified text chain (z.ai GLM → DeepSeek fallback).
Output JSONL preserves original keys and appends cleaned field.
Idempotent: skip if output exists.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

from app.core.logger import get_logger
from extract.common.llm_client import get_text_client
from extract.common.retry_policy import with_retry

logger = get_logger(__name__)

_MAX_INPUT_CHARS = 4000

_ASR_PROMPT = (
    "Sửa dấu thanh và chính tả tiếng Việt cho đoạn transcript dưới đây. "
    "Giữ nguyên ý, không thêm bớt nội dung. Trả JSON dạng {\"text\": \"...\"}.\n\n"
    "Transcript:\n{payload}"
)

_OCR_PROMPT = (
    "Làm sạch văn bản OCR tiếng Việt dưới đây: bỏ ký tự nhiễu, sửa lỗi dấu thanh, "
    "giữ nguyên thông tin. Trả JSON dạng {\"text\": \"...\"}.\n\n"
    "OCR raw:\n{payload}"
)


def _try_parse_json_text(raw: str) -> str | None:
    """Parse {"text": "..."} JSON; tolerant of code fences. None on failure."""
    if not raw:
        return None
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return None
        try:
            obj = json.loads(match.group(0))
        except (json.JSONDecodeError, ValueError):
            return None
    if isinstance(obj, dict):
        val = obj.get("text")
        if isinstance(val, str):
            return val
    return None


@with_retry(max_attempts=3, backoff_seconds=2.0)
def _call_deepseek_clean(chain: list[tuple[str, str, str]], prompt: str) -> str:
    """Single JSON chat call over the text chain (z.ai GLM → DeepSeek); first success wins."""
    from app.factory.llm_factory import _try_chain_sync

    response = _try_chain_sync(
        chain,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.1,
    )
    return response.choices[0].message.content or ""


def _iter_jsonl(path: Path) -> Iterable[dict]:
    """Yield records from a JSONL file; skip empty/invalid lines."""
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                logger.warning("Skip invalid JSONL line in %s", path)


_MODES = {
    "asr": {"src": "full_text", "dst": "full_text_clean", "prompt": _ASR_PROMPT, "id_key": "video_id"},
    "ocr": {"src": "text_concat", "dst": "text_clean", "prompt": _OCR_PROMPT, "id_key": "global_id"},
}


def _clean_record(client, record: dict, mode: str) -> dict:
    """Apply DeepSeek cleanup to a single record per mode config."""
    cfg = _MODES[mode]
    raw_text = record.get(cfg["src"]) or ""
    payload = raw_text[:_MAX_INPUT_CHARS]
    if not payload.strip():
        record[cfg["dst"]] = ""
        return record
    prompt = cfg["prompt"].format(payload=payload)
    try:
        raw = _call_deepseek_clean(client.chain, prompt)
        cleaned = _try_parse_json_text(raw)
    except Exception as exc:  # noqa: BLE001
        logger.exception("DeepSeek %s cleanup failed for %s: %s", mode, record.get(cfg["id_key"]), exc)
        cleaned = None
    record[cfg["dst"]] = cleaned if cleaned is not None else raw_text
    return record


def cleanup_text(
    input_jsonl: Path,
    output_jsonl: Path,
    mode: str = "asr",
    batch_segments: int = 50,
) -> dict:
    """Read input JSONL → DeepSeek cleanup per record → write output JSONL.

    Args:
        input_jsonl: Source JSONL. For "asr" mode expects {video_id, full_text,...};
            for "ocr" mode expects {global_id, video_id, frame_idx, text_concat,...}.
        output_jsonl: Destination JSONL (overwrites only if not exists).
        mode: "asr" or "ocr".
        batch_segments: Reserved for future batching (currently per-record).

    Returns:
        dict with counts: total, processed, cleaned_ok, cleaned_fail, skipped.
    """
    if mode not in ("asr", "ocr"):
        raise ValueError(f"mode must be 'asr' or 'ocr', got {mode!r}")

    input_jsonl = Path(input_jsonl)
    output_jsonl = Path(output_jsonl)

    if output_jsonl.exists():
        logger.info("Output exists, skipping: %s", output_jsonl)
        return {"skipped": True, "output": str(output_jsonl)}

    if not input_jsonl.exists():
        raise FileNotFoundError(f"Input JSONL not found: {input_jsonl}")

    client = get_text_client()  # fail-fast on missing key
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    processed = cleaned_ok = cleaned_fail = 0
    cfg = _MODES[mode]
    with output_jsonl.open("w", encoding="utf-8") as fh:
        for record in _iter_jsonl(input_jsonl):
            raw_val = (record.get(cfg["src"]) or "")[:_MAX_INPUT_CHARS]
            out = _clean_record(client, record, mode)
            cleaned_val = out.get(cfg["dst"], "")
            if cleaned_val and cleaned_val != raw_val:
                cleaned_ok += 1
            else:
                cleaned_fail += 1
            fh.write(json.dumps(out, ensure_ascii=False) + "\n")
            processed += 1

    return {
        "skipped": False,
        "mode": mode,
        "processed": processed,
        "cleaned_ok": cleaned_ok,
        "cleaned_fail": cleaned_fail,
        "output": str(output_jsonl),
    }
