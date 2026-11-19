"""Similar-keyframe retrieval controller.

Given a keyframe's global_id, fetches its stored PE-Core vector and ANN-searches
for the nearest neighbours. Applies MMR temporal diversification then returns
KeyframeHit objects — the same shape as KIS results so the UI can reuse the same
result renderer.

Degrades to [] on any store failure (no vector, Milvus down, Mongo down) so the
endpoint never 500s for a missing or exotic global_id.
"""
from __future__ import annotations

from app.core.logger import get_logger
from app.core.retrieval_deps import RetrievalDeps
from app.schema.agent import FusedHit
from app.schema.search_response import KeyframeHit
from app.service.search.diversify import mmr

log = get_logger(__name__)


async def find_similar(
    global_id: str,
    deps: RetrievalDeps,
    top_k: int = 100,
) -> list[KeyframeHit]:
    """Return up to top_k keyframes visually similar to global_id.

    Pipeline:
    1. get_vector(collection, global_id) — fetch the stored PE-Core embedding.
    2. ANN search in the same collection (top_k + 1 so we can drop the origin).
    3. Exclude the origin from results.
    4. Convert to FusedHit with synthetic RRF scores (1/(rank+1)).
    5. Resolve pts_time via Mongo batch_pts_time.
    6. MMR temporal diversification.
    7. Build KeyframeHit list with presigned MinIO URLs.

    Returns [] on any failure (logged at WARNING level).
    """
    collection = deps.settings.milvus_collection_pe_core

    try:
        vec = await deps.milvus_repo.get_vector(collection, global_id)
        if vec is None:
            log.warning("find_similar: no vector found", global_id=global_id)
            return []

        raw_hits = await deps.milvus_repo.search(
            collection=collection,
            query_vector=vec,
            top_k=top_k + 1,  # +1 so we can drop the origin if it appears
            source="dense_similar",
        )
    except Exception as exc:  # noqa: BLE001 — degrade gracefully on any store failure
        log.warning("find_similar: retrieval failed", global_id=global_id, error=str(exc))
        return []

    # Exclude the origin keyframe; cap to top_k.
    filtered = [h for h in raw_hits if h.global_id != global_id][:top_k]
    if not filtered:
        return []

    # Convert RankerHit → FusedHit with synthetic position-based RRF scores.
    fused: list[FusedHit] = []
    for i, hit in enumerate(filtered):
        fused.append(
            FusedHit(
                global_id=hit.global_id,
                video_id=hit.video_id,
                frame_idx=hit.frame_idx,
                rrf_score=1.0 / (i + 1),
                source_ranks={"dense_similar": i},
            )
        )

    # Resolve pts_time from Mongo (needed for MMR temporal gap deduplication).
    try:
        keys = [(h.video_id, h.frame_idx) for h in fused]
        pts_map = await deps.mongo_repo.batch_pts_time(keys)
        for hit in fused:
            hit.pts_time = pts_map.get((hit.video_id, hit.frame_idx))
    except Exception as exc:  # noqa: BLE001 — missing pts_time only disables temporal MMR
        log.warning("find_similar: pts_time resolution failed", error=str(exc))

    # MMR temporal diversification — prevents the same shot flooding results.
    diversified = mmr(
        fused,
        embeddings={},
        lambda_=deps.settings.mmr_lambda,
        gap_seconds=deps.settings.mmr_gap_seconds,
        top_k=top_k,
    )

    hits: list[KeyframeHit] = []
    for hit in diversified:
        try:
            url = deps.minio_repo.presigned_url(hit.video_id, hit.frame_idx)
        except Exception as exc:  # noqa: BLE001 — missing URL is non-fatal; UI shows placeholder
            log.warning("find_similar: presigned_url failed", global_id=hit.global_id, error=str(exc))
            url = None
        hits.append(
            KeyframeHit(
                global_id=hit.global_id,
                video_id=hit.video_id,
                frame_idx=hit.frame_idx,
                pts_time=hit.pts_time,
                score=hit.rrf_score,
                source_ranks=hit.source_ranks,
                keyframe_url=url,
            )
        )

    return hits
