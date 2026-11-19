"""Parallel batch driver for OIV4 import — ProcessPoolExecutor fan-out.

`import_oiv4()` is pure CPU + file I/O per video with no shared state, so videos
parallelize across processes with near-linear speedup. OIV4 import was the
dominant wall-time cost of the Path-A import pipeline (single-threaded it pegs
one core while 15 sit idle), which this module removes by spreading per-video
jobs over a process pool.

Design notes:
- Top-level `_run_job` + frozen `OIV4Job` dataclass keep job payloads
  serializable across the process boundary so the pool works under Windows
  `spawn` (no closures, no lambdas crossing processes). Payloads are our own
  primitives/paths only — never external data.
- A `max_workers == 1` fast path runs inline (no pool overhead, easier to debug
  a single failing shard).
- One failing video never aborts the batch: its error is captured and the rest
  continue (idempotent reruns can retry only the failed ids).
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from app.core.logger import get_logger
from extract.workers.oiv4_import_worker import import_oiv4

_logger = get_logger(__name__)


@dataclass(frozen=True)
class OIV4Job:
    """One per-video import unit. Frozen so it is hashable + process-safe."""

    video_id: str
    oiv4_dir: Path
    output_jsonl: Path
    map_keyframes_csv: Path | None = None
    score_threshold: float = 0.3


def _run_job(job: OIV4Job) -> dict:
    """Process-pool entry point: must be a top-level function to fan out."""
    return import_oiv4(
        video_id=job.video_id,
        oiv4_dir=job.oiv4_dir,
        output_jsonl=job.output_jsonl,
        score_threshold=job.score_threshold,
        map_keyframes_csv=job.map_keyframes_csv,
    )


def default_max_workers() -> int:
    """Leave one core for the OS/parent; OIV4 work is CPU + IO bound."""
    n = os.cpu_count() or 4
    return max(1, min(8, n - 1))


def _summarize(results: list[dict], errors: list[dict]) -> dict:
    total_frames = sum(r["n_frames"] for r in results)
    total_kept = sum(r["total_detections_kept"] for r in results)
    return {
        "n_videos": len(results) + len(errors),
        "n_ok": len(results),
        "n_failed": len(errors),
        "total_frames": total_frames,
        "total_detections_kept": total_kept,
        "results": results,
        "errors": errors,
    }


def import_oiv4_batch(
    jobs: Iterable[OIV4Job],
    max_workers: int | None = None,
    on_result: Callable[[dict], None] | None = None,
) -> dict:
    """Run many `import_oiv4` jobs concurrently across processes.

    Args:
        jobs: iterable of OIV4Job (one per video).
        max_workers: pool size. None → default_max_workers(). 1 → inline (no pool).
        on_result: optional callback invoked in the PARENT process for each
            completed job's stats dict (e.g. a tqdm.update). Stays in-process.

    Returns:
        Aggregate stats dict::

            {"n_videos", "n_ok", "n_failed", "total_frames",
             "total_detections_kept", "results": [...], "errors": [...]}

        Each `errors` entry is ``{"video_id": str, "error": str}``.
    """
    jobs = list(jobs)
    if not jobs:
        return _summarize([], [])

    workers = max_workers if max_workers is not None else default_max_workers()
    results: list[dict] = []
    errors: list[dict] = []

    if workers <= 1:
        for job in jobs:
            try:
                res = _run_job(job)
                results.append(res)
                if on_result is not None:
                    on_result(res)
            except Exception as exc:  # noqa: BLE001 — capture per-video, keep going
                errors.append({"video_id": job.video_id, "error": str(exc)})
                _logger.error("oiv4 batch job failed", video_id=job.video_id, error=str(exc))
        return _summarize(results, errors)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        fut_to_job = {pool.submit(_run_job, job): job for job in jobs}
        for fut in as_completed(fut_to_job):
            job = fut_to_job[fut]
            try:
                res = fut.result()
                results.append(res)
                if on_result is not None:
                    on_result(res)
            except Exception as exc:  # noqa: BLE001
                errors.append({"video_id": job.video_id, "error": str(exc)})
                _logger.error("oiv4 batch job failed", video_id=job.video_id, error=str(exc))

    return _summarize(results, errors)


def build_jobs_from_btc_layout(
    objects_root: Path,
    map_keyframes_dir: Path,
    output_dir: Path,
    score_threshold: float = 0.3,
    video_ids: Iterable[str] | None = None,
) -> list[OIV4Job]:
    """Build OIV4Job list from the BTC on-disk layout.

    Expects::

        objects_root/<video_id>/NNN.json          (per-frame detections)
        map_keyframes_dir/<video_id>.csv          (keyframe_seq -> frame_idx)

    Emits one job per video writing ``output_dir/<video_id>.jsonl``.
    `video_ids` (optional) restricts to a subset; otherwise every sub-dir of
    objects_root is used.
    """
    objects_root = Path(objects_root)
    map_keyframes_dir = Path(map_keyframes_dir)
    output_dir = Path(output_dir)

    if video_ids is None:
        vids = sorted(p.name for p in objects_root.iterdir() if p.is_dir())
    else:
        vids = list(video_ids)

    jobs: list[OIV4Job] = []
    for vid in vids:
        csv = map_keyframes_dir / f"{vid}.csv"
        jobs.append(
            OIV4Job(
                video_id=vid,
                oiv4_dir=objects_root / vid,
                output_jsonl=output_dir / f"{vid}.jsonl",
                map_keyframes_csv=csv if csv.exists() else None,
                score_threshold=score_threshold,
            )
        )
    return jobs
