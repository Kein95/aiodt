"""Path B Prefect flow — raw video full extraction (K-series, REAL wiring).

Per-video stage chain (SPEC §4 Path B; sequential by design — single Colab
GPU means parallel model loading risks OOM, see SPEC implementation notes):

    1. scene_detect    TransNetV2 cuts            → scenes/{vid}.json
    2. keyframe_select DAKE JPEG-variance peaks   → keyframes/{vid}/*.jpg
    3. pe_core_embed   PE-Core-bigG-14-448 1280d  → embeddings-pe-core/{vid}.parquet
    4. phowhisper_asr  PhoWhisper-large           → transcripts/{vid}.raw.jsonl
    5. asr_cleanup     DeepSeek VN fix            → transcripts/{vid}.jsonl
    6. paddleocr_ocr   PaddleOCR v5 lang=vi       → ocr/{vid}.raw.jsonl
    7. ocr_correct     nano-TC diacritics (local) → ocr/{vid}.jsonl
    8. yolo_objects    YOLO12 + COCO→OIV4 bridge  → objects-yolo/{vid}.jsonl
    9. glm_caption     GLM-4.6V structured JSON   → captions/{vid}.jsonl
   10. deepseek_summary transcript summarize      → summaries/{vid}.json

Workers are individually idempotent on their artifacts; the checkpoint DB
adds (video_id, stage) resume across crashes. The raw mp4 is optionally
unlinked AFTER the last mp4-consumer (ASR — not embed, which reads JPGs).
"""
from __future__ import annotations

from pathlib import Path

from prefect import flow, get_run_logger, task

from extract.common.btc_paths import find_artifact_root, resolve_data_dir
from extract.common.checkpoint import Checkpoint
from extract.common.layout import (
    CAPTIONS_SUB,
    EMBEDDINGS_PE_CORE_SUB,
    KEYFRAMES_SUB,
    OBJECTS_YOLO_SUB,
    OCR_SUB,
    SCENES_SUB,
    SUMMARIES_SUB,
    TRANSCRIPTS_SUB,
)

STAGE_SCENE = "scene_detect"
STAGE_KEYFRAME = "keyframe_select"
STAGE_EMBED = "pe_core_embed"
STAGE_ASR = "phowhisper_asr"
STAGE_ASR_CLEAN = "asr_cleanup"
STAGE_OCR = "paddleocr_ocr"
STAGE_OCR_CORRECT = "ocr_correct"
STAGE_OBJECTS = "yolo_objects"
STAGE_CAPTION = "glm_caption"
STAGE_SUMMARY = "deepseek_summary"

ALL_STAGES: tuple[str, ...] = (
    STAGE_SCENE, STAGE_KEYFRAME, STAGE_EMBED, STAGE_ASR, STAGE_ASR_CLEAN,
    STAGE_OCR, STAGE_OCR_CORRECT, STAGE_OBJECTS, STAGE_CAPTION, STAGE_SUMMARY,
)


def resolve_video_path(video_id: str, data_root: Path) -> Path:
    """Locate <vid>.mp4 under data_root ('videos' or 'video' subdir, or flat)."""
    for sub in ("videos", "video"):
        root = find_artifact_root(Path(data_root), sub)
        if root is not None and (root / f"{video_id}.mp4").exists():
            return root / f"{video_id}.mp4"
    flat = Path(data_root) / f"{video_id}.mp4"
    if flat.exists():
        return flat
    raise FileNotFoundError(f"{video_id}.mp4 not found under {data_root}")


@task(retries=1, retry_delay_seconds=30, name="scene-detect")
def scene_task(video_path: Path, out_json: Path) -> dict:
    from extract.workers.transnet_v2_worker import detect_scenes
    return detect_scenes(video_path, out_json)


@task(retries=1, retry_delay_seconds=30, name="dake-keyframes")
def keyframe_task(video_path: Path, out_dir: Path) -> dict:
    from extract.workers.dake_worker import dake_select
    return dake_select(video_path, out_dir)


@task(retries=1, retry_delay_seconds=60, name="pe-core-embed")
def embed_task(kf_dir: Path, out_parquet: Path, device: str, batch_sizes: tuple) -> dict:
    """Adaptive batch: 64 → 32 → 16 on CUDA OOM (SPEC non-functional req)."""
    from extract.workers.pe_core_worker import embed_keyframes
    last_exc: Exception | None = None
    for bs in batch_sizes:
        try:
            return embed_keyframes(kf_dir, out_parquet, batch_size=bs, device=device)
        except RuntimeError as exc:  # torch raises RuntimeError on CUDA OOM
            if "out of memory" not in str(exc).lower():
                raise
            last_exc = exc
            get_run_logger().warning("PE-Core OOM at batch=%d → retry smaller", bs)
    raise last_exc or RuntimeError("embed failed at all batch sizes")


@task(retries=2, retry_delay_seconds=30, name="phowhisper-asr")
def asr_task(video_path: Path, out_jsonl: Path) -> dict:
    from extract.workers.phowhisper_worker import transcribe
    return transcribe(video_path, out_jsonl)


@task(retries=2, retry_delay_seconds=30, name="deepseek-asr-cleanup")
def asr_cleanup_task(in_jsonl: Path, out_jsonl: Path) -> dict:
    from extract.workers.deepseek_cleanup_worker import cleanup_text
    return cleanup_text(in_jsonl, out_jsonl, mode="asr")


@task(retries=1, retry_delay_seconds=30, name="paddleocr")
def ocr_task(kf_dir: Path, out_jsonl: Path) -> dict:
    from extract.workers.paddleocr_worker import ocr_keyframes
    return ocr_keyframes(kf_dir, out_jsonl)


@task(retries=1, retry_delay_seconds=30, name="nano-tc-ocr-correct")
def ocr_correct_task(in_jsonl: Path, out_jsonl: Path) -> dict:
    from extract.workers.nano_tc_ocr_correct_worker import correct_ocr_jsonl
    return correct_ocr_jsonl(in_jsonl, out_jsonl)


@task(retries=1, retry_delay_seconds=30, name="yolo12-objects")
def objects_task(kf_dir: Path, out_jsonl: Path, device: str) -> dict:
    from extract.workers.coco_to_oiv4_worker import bridge_coco_jsonl
    from extract.workers.yolov12_worker import detect_objects
    raw = out_jsonl.parent / f"{out_jsonl.stem}.raw.jsonl"
    detect_objects(kf_dir, raw, device=device)
    return bridge_coco_jsonl(raw, out_jsonl)


@task(retries=2, retry_delay_seconds=60, name="glm-caption")
def caption_task(kf_dir: Path, out_jsonl: Path, max_frames: int | None) -> dict:
    from extract.workers.caption_worker import caption_keyframes
    return caption_keyframes(kf_dir, out_jsonl, max_frames_per_video=max_frames)


@task(retries=2, retry_delay_seconds=30, name="deepseek-summary")
def summary_task(transcripts_jsonl: Path, out_json: Path, video_id: str) -> dict:
    import json
    from extract.workers.summary_worker import summarize_video
    segments: list[dict] = []
    if transcripts_jsonl.exists():
        with transcripts_jsonl.open("r", encoding="utf-8") as fh:
            rec = json.loads(fh.readline() or "{}")
        segments = [
            {"video_id": video_id, "text": s.get("text", "")}
            for s in rec.get("segments", [])
        ]
    return summarize_video(segments, out_json)


@flow(name="aic2026-full-extract")
def full_extract_video(
    video_id: str,
    video_path: Path | None = None,
    ckpt: Checkpoint | None = None,
    output_root: Path | None = None,
    data_root: Path | None = None,
    device: str = "cuda",
    embed_batch_sizes: tuple = (64, 32, 16),
    caption_max_frames: int | None = None,
    skip_stages: tuple = (),
    delete_video_after: bool = False,
) -> dict:
    """Path B full extraction for one K-series video. Idempotent + resumable.

    Args:
        video_id: Canonical id ("K01_V001").
        video_path: Raw mp4; resolved under data_root if None.
        ckpt: Checkpoint store (created at ./extract.db if None).
        output_root: Artifact root; default <data_root>/.extracted/.
        data_root: BTC data root; default env AIC_DATA_DIR.
        device: "cuda" | "cpu" (workers degrade gracefully on cpu).
        embed_batch_sizes: PE-Core adaptive OOM ladder.
        caption_max_frames: Cap GLM caption calls per video (cost control).
        skip_stages: Stage names to skip (e.g. ("glm_caption",) when offline).
        delete_video_after: Unlink mp4 after last mp4-consumer stage (Colab
            disk hygiene; default False for local safety).

    Returns:
        {"video_id": ..., "stages": {stage: stats|"already_done"|"skipped"}}.
    """
    logger = get_run_logger()
    ckpt = ckpt or Checkpoint(Path("extract.db"))
    data_root = Path(data_root) if data_root else resolve_data_dir()
    output_root = Path(output_root) if output_root else data_root / ".extracted"

    # Resolve the raw mp4 lazily. Only scene/keyframe/asr consume it; on an
    # idempotent re-run those stages are already checkpointed AND the mp4 may
    # have been deleted (delete_video_after disk hygiene), so eager resolution
    # would raise FileNotFoundError for work that is already done. Resolve only
    # when an mp4-consuming stage actually has to run; else use an unused
    # sentinel path (never touched — those stages short-circuit in the loop).
    if video_path is not None:
        video_path = Path(video_path)
    else:
        mp4_stages = (STAGE_SCENE, STAGE_KEYFRAME, STAGE_ASR)
        need_mp4 = any(s not in skip_stages and not ckpt.is_done(video_id, s) for s in mp4_stages)
        video_path = resolve_video_path(video_id, data_root) if need_mp4 else data_root / f"{video_id}.mp4"

    kf_dir = output_root / KEYFRAMES_SUB / video_id
    transcripts_final = output_root / TRANSCRIPTS_SUB / f"{video_id}.jsonl"
    plan: list[tuple[str, object, tuple]] = [
        (STAGE_SCENE, scene_task, (video_path, output_root / SCENES_SUB / f"{video_id}.json")),
        (STAGE_KEYFRAME, keyframe_task, (video_path, kf_dir)),
        (STAGE_EMBED, embed_task, (kf_dir, output_root / EMBEDDINGS_PE_CORE_SUB / f"{video_id}.parquet", device, embed_batch_sizes)),
        (STAGE_ASR, asr_task, (video_path, output_root / TRANSCRIPTS_SUB / f"{video_id}.raw.jsonl")),
        (STAGE_ASR_CLEAN, asr_cleanup_task, (output_root / TRANSCRIPTS_SUB / f"{video_id}.raw.jsonl", transcripts_final)),
        (STAGE_OCR, ocr_task, (kf_dir, output_root / OCR_SUB / f"{video_id}.raw.jsonl")),
        (STAGE_OCR_CORRECT, ocr_correct_task, (output_root / OCR_SUB / f"{video_id}.raw.jsonl", output_root / OCR_SUB / f"{video_id}.jsonl")),
        (STAGE_OBJECTS, objects_task, (kf_dir, output_root / OBJECTS_YOLO_SUB / f"{video_id}.jsonl", device)),
        (STAGE_CAPTION, caption_task, (kf_dir, output_root / CAPTIONS_SUB / f"{video_id}.jsonl", caption_max_frames)),
        (STAGE_SUMMARY, summary_task, (transcripts_final, output_root / SUMMARIES_SUB / f"{video_id}.json", video_id)),
    ]

    stages: dict[str, object] = {}
    for stage, fn, args in plan:
        if stage in skip_stages:
            stages[stage] = "skipped"
            continue
        if ckpt.is_done(video_id, stage):
            stages[stage] = "already_done"
            continue
        logger.info("video=%s stage=%s start", video_id, stage)
        stages[stage] = fn(*args)  # type: ignore[operator]
        ckpt.mark_done(video_id, stage)
        # Disk hygiene: mp4 consumers are scene/keyframe/asr — drop after ASR.
        if delete_video_after and stage == STAGE_ASR and video_path.exists():
            video_path.unlink()
            logger.info("video=%s mp4 unlinked (disk hygiene)", video_id)

    return {"video_id": video_id, "stages": stages}
