"""Append-only query history log (JSONL) — no DB.

Records every retrieval query the operator runs (task, query text, latency,
result count, top hit) plus an optional pass/fail verdict marked later. One
JSONL file under ``<repo>/data/`` guarded by a process-local lock.

SINGLE-PROCESS ONLY: the lock is in-process, so this is correct only when uvicorn
runs without ``--workers`` (it does). ``id`` is monotonic
(max existing id + 1) over the *parsed* records, so it can't collide with a
corrupt/blank line the way a raw line-count would.
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
_LOG_PATH = _ROOT / "data" / "query_history.jsonl"
_LOCK = threading.Lock()


def _read_lines() -> list[str]:
    if not _LOG_PATH.exists():
        return []
    with _LOG_PATH.open("r", encoding="utf-8") as f:
        return f.readlines()


def _parse(lines: list[str]) -> list[dict]:
    out: list[dict] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def _atomic_write(lines: list[str]) -> None:
    """Write all lines via temp file + os.replace so a crash can't truncate the log."""
    tmp = _LOG_PATH.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.writelines(lines)
    os.replace(tmp, _LOG_PATH)


def log_query(entry: dict) -> dict:
    """Append one query record; assigns monotonic ``id`` + ``ts`` (if absent)."""
    _LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {**entry}
    # The client may send ts=None (pydantic default) → setdefault wouldn't fill it.
    if not record.get("ts"):
        record["ts"] = datetime.now(timezone.utc).isoformat()
    record.setdefault("verdict", None)
    with _LOCK:
        records = _parse(_read_lines())
        record["id"] = max(
            (r["id"] for r in records if isinstance(r.get("id"), int)), default=-1
        ) + 1
        with _LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def recent(limit: int = 100) -> list[dict]:
    """Most recent ``limit`` records, newest first."""
    with _LOCK:
        records = _parse(_read_lines())
    return records[-limit:][::-1]


def rate(entry_id: int, verdict: str | None, chosen: str | None = None,
         rated_by: str | None = None) -> bool:
    """Set ``verdict`` ('pass'|'fail'|None) on the record with ``id == entry_id``.

    ``chosen`` ghi lai DONG duoc cho la dung ("L30_V072,459[,dap an]") va ``rated_by`` ghi ai
    cham. Mot ban ghi chi co "pass" thi lan doi chieu sau khong con gi de doi chieu: khong biet
    dat o dong nao, cung khong biet ai da ket luan the.
    """
    with _LOCK:
        out_lines: list[str] = []
        changed = False
        for line in _read_lines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError:
                out_lines.append(stripped + "\n")  # keep corrupt line untouched
                continue
            if rec.get("id") == entry_id:
                rec["verdict"] = verdict
                # Bo cham (verdict=None) thi xoa luon dau vet cham, de khong con lai mot dong
                # "chosen" mo coi trong ma khong ai biet no thuoc ket luan nao.
                if verdict is None:
                    rec.pop("chosen", None)
                    rec.pop("rated_by", None)
                else:
                    if chosen is not None:
                        rec["chosen"] = chosen
                    if rated_by is not None:
                        rec["rated_by"] = rated_by
                changed = True
            out_lines.append(json.dumps(rec, ensure_ascii=False) + "\n")
        if changed:
            _atomic_write(out_lines)
    return changed


def clear() -> None:
    """Wipe the log — but keep the last wiped copy as ``.bak`` so a stray DELETE
    (the endpoint is reachable over the public tunnel) is recoverable."""
    with _LOCK:
        if _LOG_PATH.exists():
            os.replace(_LOG_PATH, _LOG_PATH.with_suffix(".jsonl.bak"))
