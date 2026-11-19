"""BTC media-info (YouTube JSON) -> MongoDB-ready doc import worker.

BTC media-info ships YouTube metadata snapshots per video (author, channel,
description, keywords, length, title, watch_url, …). This worker normalizes
the doc into our Mongo `media_info` collection shape, preserving the raw
payload under `raw_metadata` for later forensic inspection.

Workflow #3 verified: `length` is already JSON integer (seconds), no cast quirk.
"""
from __future__ import annotations

import json
from pathlib import Path


def import_media_info(video_id: str, json_path: Path) -> dict:
    """Load BTC media-info JSON and return a Mongo-ready document.

    Args:
        video_id: Canonical video id (e.g. "L21_V001").
        json_path: Path to BTC <video_id>.json (UTF-8).

    Returns:
        Mongo-ready dict::

            {
              "video_id":       "L21_V001",
              "author":         "...",
              "channel_id":     "UC...",
              "channel_url":    "https://...",
              "description":    "...",
              "keywords":       ["...", ...],
              "length_seconds": 1262,
              "raw_metadata":   {<verbatim YouTube JSON>},
            }

    Raises:
        FileNotFoundError: json_path missing.
        ValueError: payload is not a JSON object.

    Example:
        >>> import_media_info("L21_V001",
        ...                   Path(".../media-info/L21_V001.json"))
        {'video_id': 'L21_V001', 'author': '...', 'length_seconds': 1262, ...}
    """
    json_path = Path(json_path)
    if not json_path.exists():
        raise FileNotFoundError(f"media-info JSON not found: {json_path}")

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(
            f"{video_id}: media-info payload must be JSON object, got {type(payload).__name__}"
        )

    keywords_raw = payload.get("keywords") or []
    keywords = [str(k) for k in keywords_raw] if isinstance(keywords_raw, list) else []

    return {
        "video_id": video_id,
        "author": str(payload.get("author") or ""),
        "channel_id": str(payload.get("channel_id") or ""),
        "channel_url": str(payload.get("channel_url") or ""),
        "description": str(payload.get("description") or ""),
        "keywords": keywords,
        "length_seconds": int(payload.get("length") or 0),
        "raw_metadata": payload,
    }
