"""Top-level Prefect orchestrator for AIC2026 extract pipeline.

Dispatches to Path A (`import_batch1`) for L-series videos with BTC
pre-computed artifacts, or to Path B (`full_extract_video`) for K-series
videos requiring raw extraction (TransNetV2 → DAKE → PE-Core → ASR/OCR
→ caption → summarize).

Batch param semantics (per SPEC §4, REVISED after 2025-data audit):
    "L" → Path A (import). NOTE: BTC 2025 ships pre-computes for BOTH
          batches (clip-features/map-keyframes/objects/media-info -b1 AND
          -b2), plus our own full-corpus pe-core-features (1478 npy). So
          for the 2025 practice corpus, K-series ALSO goes through Path A —
          call with batch="L" + data_root="<...>/video batch 2".
    "K" → Path B (full GPU extraction) — reserve for AIC 2026 data if BTC
          ships raw mp4 without pre-computes.
"""
from __future__ import annotations

from pathlib import Path

from prefect import flow, get_run_logger
from prefect.task_runners import ConcurrentTaskRunner

from extract.common.checkpoint import Checkpoint
from extract.flows.full_extract_flow import full_extract_video
from extract.flows.import_flow import import_batch1


@flow(name="aic2026-master-extract", task_runner=ConcurrentTaskRunner())
def master_extract(
    video_ids: list[str],
    batch: str = "L",
    checkpoint_db: Path = Path("extract.db"),
    backup_dir: Path | None = None,
    backup_every: int = 10,
    data_root: Path | None = None,
    output_root: Path | None = None,
    pe_features_root: Path | None = None,
    **path_b_kwargs,
) -> dict:
    """Dispatch extraction by batch prefix and aggregate stats.

    Args:
        video_ids: Canonical video ids (e.g. ["L21_V001", "L21_V002"]).
        batch: "L" → Path A import flow; "K" → Path B full extract flow.
        checkpoint_db: SQLite path for resume-after-crash state.
        backup_dir: If set (e.g. Drive mount), checkpoint DB is snapshotted
            here every `backup_every` videos and at flow end.
        backup_every: Snapshot cadence in videos (Path B loop).
        **path_b_kwargs: Forwarded to full_extract_video (data_root,
            output_root, device, skip_stages, delete_video_after, ...).

    Returns:
        Aggregated stats dict::

            {"batch": "L", "n_videos": 873, "path": "A", "results": {...}}
    """
    logger = get_run_logger()
    ckpt = Checkpoint(Path(checkpoint_db))

    batch_prefix = (batch or "L").upper()[:1]
    logger.info(
        "master_extract: batch=%s n_videos=%d ckpt=%s",
        batch_prefix,
        len(video_ids),
        checkpoint_db,
    )

    if batch_prefix == "L":
        results = import_batch1(
            video_ids=video_ids,
            ckpt=ckpt,
            data_root=data_root,
            output_root=output_root,
            pe_features_root=pe_features_root,
        )
        path_label = "A"
    elif batch_prefix == "K":
        per_video: dict[str, dict] = {}
        for i, vid in enumerate(video_ids, start=1):
            try:
                per_video[vid] = full_extract_video(
                    video_id=vid, ckpt=ckpt, data_root=data_root,
                    output_root=output_root, **path_b_kwargs
                )
            except Exception as exc:  # noqa: BLE001 — one bad video must not abort the batch
                logger.error("video=%s FAILED, skipping to keep batch alive: %s", vid, exc)
                per_video[vid] = {"video_id": vid, "error": str(exc)}
            if backup_dir is not None and i % max(1, backup_every) == 0:
                ckpt.backup(Path(backup_dir))
                logger.info("checkpoint backup at video %d/%d", i, len(video_ids))
        results = {"per_video": per_video, "n_videos": len(per_video)}
        path_label = "B"
    else:
        raise ValueError(
            f"Unknown batch prefix {batch_prefix!r} (expected 'L' or 'K')"
        )

    if backup_dir is not None:
        ckpt.backup(Path(backup_dir))

    stats = {
        "batch": batch_prefix,
        "path": path_label,
        "n_videos": len(video_ids),
        "results": results,
        "checkpoint_stats": ckpt.stats(),
    }
    logger.info("master_extract done: %s", stats["checkpoint_stats"])
    return stats
