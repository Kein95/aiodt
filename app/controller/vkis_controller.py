"""VKIS (visual clip → similar videos) retrieval orchestration.

Pipeline: decode clip → PE-Core embed sampled frames → mean+max pool → Milvus
multi-vector search → per-video aggregation → pts_time + presigned URL.
"""
from __future__ import annotations

import asyncio

from app.core.logger import get_logger
from app.core.retrieval_deps import RetrievalDeps
from app.schema.search_response import VideoFrameHit
from app.service.search.dense_search import dense_search_multi
from app.service.search.vkis_aggregator import aggregate_by_video

log = get_logger(__name__)

_CANDIDATE_TOP = 300


async def vkis_search(
    clip_path: str,
    deps: RetrievalDeps,
    top_k: int = 100,
) -> list[VideoFrameHit]:
    settings = deps.settings

    # Clip decode + embedding is CPU/GPU heavy → off the event loop.
    agg = await asyncio.to_thread(deps.clip_aggregator.aggregate, clip_path)
    vectors = [v for v in (agg.get("mean"), agg.get("max")) if v]
    if not vectors:
        log.warning("vkis: clip produced no embeddings", clip=clip_path)
        return []

    raw = await dense_search_multi(
        deps.milvus_repo,
        settings.milvus_collection_pe_core,
        vectors,
        top_k=_CANDIDATE_TOP,
        source="vkis",
    )
    if not raw:
        return []

    video_hits = aggregate_by_video(raw, top_videos=top_k, per_video_top=3)

    keys = [(v.video_id, v.frame_idx) for v in video_hits]
    pts_map = await deps.mongo_repo.batch_pts_time(keys)
    for v in video_hits:
        v.pts_time = pts_map.get((v.video_id, v.frame_idx))
        v.keyframe_url = deps.minio_repo.presigned_url(v.video_id, v.frame_idx)
    return video_hits
