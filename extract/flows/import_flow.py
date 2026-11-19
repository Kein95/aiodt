"""Path A Prefect flow — import BTC pre-computed artifacts (batch 1, L21-L30).

Each per-video stage runs as a separate `@task` so Prefect's
`ConcurrentTaskRunner` can parallelize across videos and across stages.
Tasks are idempotent: completed (video_id, stage) pairs are stored in the
checkpoint DB and skipped on resume.

Stages (per SPEC §4, Path A):
    clip_features  : .npy (float16, 512d)        → Parquet shard for Milvus
    map_keyframes  : .csv (n,pts_time,fps,fidx)  → JSON sidecar for Mongo/ES
    oiv4           : per-frame *.json detections → JSONL for ES lexical channel
    media_info     : YouTube JSON                → Mongo media_info doc
    pe_core        : pre-extracted .npy (1280d)  → Parquet shard for Milvus
"""
from __future__ import annotations

import inspect
from pathlib import Path

from prefect import flow, get_run_logger, task

from extract.common.btc_paths import find_artifact_root_any, resolve_data_dir
from extract.common.checkpoint import Checkpoint
from extract.common.layout import (
    CLIP_FEATURES_SUB,
    EMBEDDINGS_PE_CORE_SUB,
    MAP_KEYFRAMES_SUB,
    MEDIA_INFO_SUB,
    OBJECTS_SUB,
)
from extract.workers.clip_features_import_worker import import_clip_features
from extract.workers.map_keyframes_import_worker import import_map_keyframes
from extract.workers.media_info_import_worker import import_media_info
from extract.workers.oiv4_import_worker import import_oiv4
from extract.workers.pe_core_features_import_worker import import_pe_core_features

# Source BTC subfolder names (HF-rename layout). clip-features-32 is the
# raw upstream dir; CLIP_FEATURES_SUB is our normalized output dir.
# Batch-2 quirk: inner dirs may repeat the outer archive name (-b2 suffix).
_CLIP_SRC_DIRS = ["clip-features-32", "clip-features-32-b2"]
_MAP_SRC_DIRS = [MAP_KEYFRAMES_SUB, f"{MAP_KEYFRAMES_SUB}-b2"]
_OIV4_SRC_DIRS = [OBJECTS_SUB, f"{OBJECTS_SUB}-b2"]
_MEDIA_SRC_DIRS = [MEDIA_INFO_SUB, f"{MEDIA_INFO_SUB}-b2"]
# Pre-extracted PE-Core npy corpus (modul hcmai/pe_core_extract_colab.py).
_PE_SRC_DIRS = ["pe-core-features"]

# Stage labels recorded in checkpoint DB.
STAGE_CLIP = "import_clip_features"
STAGE_MAP = "import_map_keyframes"
STAGE_OIV4 = "import_oiv4"
STAGE_MEDIA = "import_media_info"
STAGE_PE = "import_pe_core_features"


def _accepts_kwarg(fn, name: str) -> bool:
    """Forward-compat probe: True iff `fn` accepts `name` as a parameter.

    Used to pass the map_keyframes CSV to Path A workers once the
    shared-utils-workers refactor lands without breaking pre-refactor
    signatures in the meantime.
    """
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _call_with_map_csv(fn, args: tuple, map_csv: Path | None) -> dict:
    """Forward the map-keyframes CSV under whichever kwarg the worker exposes.

    PILOT FINDING (2026-06-10, K01_V001): probing ONLY "map_csv" while the
    workers actually take "map_keyframes_csv" made clip/oiv4 silently fall
    back to keyframe_seq surrogates — global_id then mismatched PE-Core rows
    and, worse, the Codabench frame_idx key. Probe both names, prefer the
    canonical one, and FAIL LOUD if a CSV was supplied but no kwarg matched.
    """
    if map_csv is None:
        return fn(*args)
    for kwarg in ("map_keyframes_csv", "map_csv"):
        if _accepts_kwarg(fn, kwarg):
            return fn(*args, **{kwarg: map_csv})
    raise TypeError(
        f"{fn.__name__} accepts neither 'map_keyframes_csv' nor 'map_csv' "
        "— frame_idx resolution would silently degrade to keyframe_seq."
    )


@task(retries=3, retry_delay_seconds=10, name="clip-features-import")
def clip_features_import_task(
    video_id: str,
    npy_path: Path,
    output_path: Path,
    map_csv: Path | None = None,
) -> dict:
    """Resolves frame_idx via the map-keyframes CSV (canonical join key)."""
    return _call_with_map_csv(
        import_clip_features, (video_id, npy_path, output_path), map_csv
    )


@task(retries=3, retry_delay_seconds=10, name="map-keyframes-import")
def map_keyframes_import_task(
    video_id: str, csv_path: Path, output_json: Path
) -> dict:
    return import_map_keyframes(video_id, csv_path, output_json)


@task(retries=3, retry_delay_seconds=10, name="oiv4-import")
def oiv4_import_task(
    video_id: str,
    oiv4_dir: Path,
    output_jsonl: Path,
    map_csv: Path | None = None,
) -> dict:
    """Resolves frame_idx via the map-keyframes CSV (canonical join key)."""
    return _call_with_map_csv(
        import_oiv4, (video_id, oiv4_dir, output_jsonl), map_csv
    )


@task(retries=3, retry_delay_seconds=10, name="pe-core-features-import")
def pe_core_import_task(
    video_id: str,
    npy_path: Path,
    output_path: Path,
    map_csv: Path | None = None,
) -> dict:
    return import_pe_core_features(
        video_id, npy_path, output_path, map_keyframes_csv=map_csv
    )


@task(retries=3, retry_delay_seconds=10, name="media-info-import")
def media_info_import_task(video_id: str, json_path: Path, output_json: Path) -> dict:
    doc = import_media_info(video_id, json_path)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    import json as _json  # local import keeps top-of-file imports lean

    output_json.write_text(_json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return {"video_id": video_id, "length_seconds": doc["length_seconds"]}


@flow(name="aic2026-import-batch1")
def import_batch1(
    video_ids: list[str],
    data_root: Path | None = None,
    ckpt: Checkpoint | None = None,
    output_root: Path | None = None,
    pe_features_root: Path | None = None,
) -> dict:
    """Import BTC pre-computed artifacts for a batch of videos (L or K).

    Args:
        video_ids: Canonical video ids (e.g. ["L21_V001", ...]).
        data_root: BTC data root; defaults to env AIC_DATA_DIR (resolve_data_dir).
        ckpt: Optional checkpoint instance; created at ./extract.db if None.
        output_root: Per-video output root; defaults to <data_root>/.imported/.
        pe_features_root: Pre-extracted PE-Core npy dir. The 1478-video corpus
            lives at the TOP data root (sibling of the batch dirs), so when
            data_root points at one batch, pass this explicitly.

    Returns:
        Dict aggregating per-video, per-stage stats.
    """
    logger = get_run_logger()
    if ckpt is None:
        ckpt = Checkpoint(Path("extract.db"))
    if data_root is None:
        data_root = resolve_data_dir()
    if output_root is None:
        output_root = Path(data_root) / ".imported"

    root = Path(data_root)
    clip_root = find_artifact_root_any(root, _CLIP_SRC_DIRS, must_contain_glob="*.npy")
    map_root = find_artifact_root_any(root, _MAP_SRC_DIRS, must_contain_glob="*.csv")
    oiv4_root = find_artifact_root_any(root, _OIV4_SRC_DIRS, must_contain_glob="*/*.json")
    media_root = find_artifact_root_any(root, _MEDIA_SRC_DIRS, must_contain_glob="*.json")
    pe_root = (
        Path(pe_features_root)
        if pe_features_root is not None
        else find_artifact_root_any(root, _PE_SRC_DIRS, must_contain_glob="*.npy")
    )

    logger.info(
        "import_batch1: data_root=%s n_videos=%d clip=%s map=%s oiv4=%s media=%s pe=%s",
        data_root,
        len(video_ids),
        clip_root,
        map_root,
        oiv4_root,
        media_root,
        pe_root,
    )

    out_clip = Path(output_root) / CLIP_FEATURES_SUB
    out_map = Path(output_root) / MAP_KEYFRAMES_SUB
    out_oiv4 = Path(output_root) / OBJECTS_SUB
    out_media = Path(output_root) / MEDIA_INFO_SUB
    out_pe = Path(output_root) / EMBEDDINGS_PE_CORE_SUB

    per_video: dict[str, dict] = {}
    for vid in video_ids:
        stats: dict[str, dict | str] = {}
        futures: dict[str, object] = {}

        # frame_idx canonical join key lives in the map_keyframes CSV;
        # forward it to clip + oiv4 workers so global_id uses frame_idx.
        map_csv = map_root / f"{vid}.csv" if map_root is not None else None

        if clip_root is not None and not ckpt.is_done(vid, STAGE_CLIP):
            futures[STAGE_CLIP] = clip_features_import_task.submit(
                vid, clip_root / f"{vid}.npy", out_clip / f"{vid}.parquet",
                map_csv=map_csv,
            )
        if map_root is not None and not ckpt.is_done(vid, STAGE_MAP):
            futures[STAGE_MAP] = map_keyframes_import_task.submit(
                vid, map_root / f"{vid}.csv", out_map / f"{vid}.json"
            )
        if oiv4_root is not None and not ckpt.is_done(vid, STAGE_OIV4):
            futures[STAGE_OIV4] = oiv4_import_task.submit(
                vid, oiv4_root / vid, out_oiv4 / f"{vid}.jsonl",
                map_csv=map_csv,
            )
        if media_root is not None and not ckpt.is_done(vid, STAGE_MEDIA):
            futures[STAGE_MEDIA] = media_info_import_task.submit(
                vid, media_root / f"{vid}.json", out_media / f"{vid}.json"
            )
        if (
            pe_root is not None
            and (pe_root / f"{vid}.npy").exists()
            and not ckpt.is_done(vid, STAGE_PE)
        ):
            futures[STAGE_PE] = pe_core_import_task.submit(
                vid, pe_root / f"{vid}.npy", out_pe / f"{vid}.parquet",
                map_csv=map_csv,
            )

        for stage, fut in futures.items():
            try:
                result = fut.result()
                stats[stage] = result
                ckpt.mark_done(vid, stage)
            except Exception as exc:  # task already retried 3x; log + record
                logger.error("video=%s stage=%s failed: %s", vid, stage, exc)
                stats[stage] = {"error": str(exc)}

        # Stages already done in a prior run.
        for stage in (STAGE_CLIP, STAGE_MAP, STAGE_OIV4, STAGE_MEDIA, STAGE_PE):
            if stage not in stats and ckpt.is_done(vid, stage):
                stats[stage] = "already_done"

        per_video[vid] = stats

    return {"n_videos": len(video_ids), "per_video": per_video}
