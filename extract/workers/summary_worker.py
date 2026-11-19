"""DeepSeek video-level summary worker.

Input: per-video list of ASR transcript segments.
Output: JSON {video_id, summary_short, summary_long, named_entities, key_events}.

Per SPEC v1.6+: text tasks run the unified text chain (z.ai GLM → DeepSeek). Idempotent.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from app.core.logger import get_logger
from extract.common.llm_client import get_text_client
from extract.common.retry_policy import with_retry

logger = get_logger(__name__)

_MAX_INPUT_CHARS = 6000

_PROMPT = (
    "Bạn được cấp một transcript video. Hãy:\n"
    "1) Tóm tắt ngắn (1 câu) → summary_short.\n"
    "2) Tóm tắt dài (3-5 câu) → summary_long.\n"
    "3) Liệt kê thực thể (người, địa danh, tổ chức, sản phẩm) → named_entities (mảng string).\n"
    "4) Liệt kê sự kiện chính theo thứ tự thời gian → key_events (mảng string).\n"
    "Trả JSON duy nhất với 4 keys trên.\n\n"
    "Transcript:\n{payload}"
)


def _try_parse_summary_json(raw: str) -> dict | None:
    """Parse summary JSON; tolerant of code fences."""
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
    return obj if isinstance(obj, dict) else None


@with_retry(max_attempts=3, backoff_seconds=2.0)
def _call_deepseek_summary(chain: list[tuple[str, str, str]], prompt: str) -> str:
    """Single JSON chat call over the text chain (z.ai GLM → DeepSeek); first success wins."""
    from app.factory.llm_factory import _try_chain_sync

    response = _try_chain_sync(
        chain,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.1,
    )
    return response.choices[0].message.content or ""


def summarize_video(transcript_jsonl_for_video: list[dict], output_json: Path) -> dict:
    """Summarize a single video's transcripts → JSON file.

    Args:
        transcript_jsonl_for_video: List of segment dicts. Each is expected to have
            a "text" field; "video_id" is taken from the first segment if present.
        output_json: Destination JSON file path. Idempotent: skip if exists.

    Returns:
        dict result with keys: video_id, summary_short, summary_long,
        named_entities, key_events. Empty fields on failure.
    """
    output_json = Path(output_json)
    if output_json.exists():
        logger.info("Output exists, skipping: %s", output_json)
        with output_json.open("r", encoding="utf-8") as fh:
            existing: dict = json.load(fh)
        existing["skipped"] = True
        return existing

    video_id = ""
    parts: list[str] = []
    for seg in transcript_jsonl_for_video:
        if not video_id and seg.get("video_id"):
            video_id = str(seg["video_id"])
        txt = seg.get("text") or ""
        if txt:
            parts.append(str(txt).strip())
    concat = " ".join(parts)[:_MAX_INPUT_CHARS]

    result: dict = {
        "video_id": video_id,
        "summary_short": "",
        "summary_long": "",
        "named_entities": [],
        "key_events": [],
    }

    if not concat.strip():
        logger.warning("Empty transcript for video %s; writing empty summary", video_id)
    else:
        client = get_text_client()  # fail-fast on missing key
        prompt = _PROMPT.format(payload=concat)
        try:
            raw = _call_deepseek_summary(client.chain, prompt)
            parsed = _try_parse_summary_json(raw)
        except Exception as exc:  # noqa: BLE001
            logger.exception("DeepSeek summary failed for %s: %s", video_id, exc)
            parsed = None
        if parsed:
            result["summary_short"] = str(parsed.get("summary_short") or "")
            result["summary_long"] = str(parsed.get("summary_long") or "")
            ne = parsed.get("named_entities") or []
            ke = parsed.get("key_events") or []
            result["named_entities"] = [str(x) for x in ne] if isinstance(ne, list) else []
            result["key_events"] = [str(x) for x in ke] if isinstance(ke, list) else []

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    return result
