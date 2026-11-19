"""SQLite-backed checkpoint helper for Prefect-driven extraction stages.

Tracks (video_id, stage) completion to enable idempotent resume across
crash/restart cycles. Per Workflow #3 finding: extraction must be
restartable since GPU-bound stages (CLIP/PE-Core encode, ASR, OCR) are
expensive and partial failures are common.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS states (
    video_id TEXT NOT NULL,
    stage    TEXT NOT NULL,
    ts       TEXT NOT NULL,
    PRIMARY KEY (video_id, stage)
);
CREATE INDEX IF NOT EXISTS idx_states_stage ON states(stage);
"""


class Checkpoint:
    """SQLite-backed (video_id, stage) completion tracker."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def mark_done(self, video_id: str, stage: str) -> None:
        """Record (video_id, stage) as completed. Idempotent."""
        ts = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO states(video_id, stage, ts) VALUES (?, ?, ?)",
                (video_id, stage, ts),
            )

    def is_done(self, video_id: str, stage: str) -> bool:
        """Return True if (video_id, stage) has been marked done."""
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT 1 FROM states WHERE video_id = ? AND stage = ? LIMIT 1",
                (video_id, stage),
            )
            return cur.fetchone() is not None

    def pending(self, video_ids: list[str], stage: str) -> list[str]:
        """Return video_ids in input not yet completed for given stage.

        Preserves input order.
        """
        if not video_ids:
            return []
        with self._connect() as conn:
            placeholders = ",".join("?" * len(video_ids))
            cur = conn.execute(
                f"SELECT video_id FROM states WHERE stage = ? AND video_id IN ({placeholders})",
                (stage, *video_ids),
            )
            done = {row[0] for row in cur.fetchall()}
        return [vid for vid in video_ids if vid not in done]

    def stats(self) -> dict:
        """Return per-stage completion counts."""
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT stage, COUNT(*) FROM states GROUP BY stage ORDER BY stage"
            )
            by_stage = {row[0]: row[1] for row in cur.fetchall()}
            total = sum(by_stage.values())
        return {"total": total, "by_stage": by_stage}

    def backup(self, dest_dir: Path) -> Path:
        """Copy the SQLite DB to dest_dir (e.g. mounted Google Drive).

        Replaces the SPEC's GCS sync: on Colab Pro+ a Drive mount is already
        a persistent filesystem, so a consistent-snapshot copy is enough to
        survive session disconnects. Uses sqlite3 backup API so a copy taken
        mid-write is still consistent (WAL mode).

        Returns the backup file path.
        """
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / self.db_path.name
        with self._connect() as src, sqlite3.connect(str(dest)) as dst:
            src.backup(dst)
        return dest
