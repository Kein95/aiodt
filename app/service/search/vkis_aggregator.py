"""VKIS aggregation — collapse keyframe hits into ranked unique videos. Pure.

A VKIS query asks for the most relevant *videos*, not frames. We group hits by
video, score each group by the sum of its top-N keyframe scores (rewarding
videos with several strong matches over one lucky frame), and surface a
representative frame — the single highest-scoring keyframe — per video.
"""
from __future__ import annotations

from collections import defaultdict

from app.schema.agent import RankerHit
from app.schema.search_response import VideoFrameHit


def aggregate_by_video(
    hits: list[RankerHit],
    top_videos: int = 100,
    per_video_top: int = 3,
) -> list[VideoFrameHit]:
    """Group keyframe hits by video and rank videos by summed top-N scores.

    Args:
        hits: keyframe-level hits (already merged across mean/max-pool searches).
        top_videos: number of unique videos to return.
        per_video_top: how many of a video's best keyframes contribute to its
            aggregate score.

    Returns:
        VideoFrameHit list sorted by ``(-score, video_id)``. ``frame_idx`` is the
        representative (highest-score) keyframe; ``n_hits`` is the group size.
    """
    groups: dict[str, list[RankerHit]] = defaultdict(list)
    for hit in hits:
        groups[hit.video_id].append(hit)

    out: list[VideoFrameHit] = []
    for video_id, group in groups.items():
        ordered = sorted(group, key=lambda h: (-h.score, h.frame_idx))
        agg_score = sum(h.score for h in ordered[:per_video_top])
        rep = ordered[0]
        out.append(
            VideoFrameHit(
                video_id=video_id,
                frame_idx=rep.frame_idx,
                global_id=rep.global_id,
                score=agg_score,
                n_hits=len(group),
            )
        )

    out.sort(key=lambda v: (-v.score, v.video_id))
    return out[:top_videos]
