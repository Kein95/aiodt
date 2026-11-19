"""TRAKE orchestration: decompose → per-event KIS → per-video DP align → aggregate.

The candidate video set is the UNION of videos appearing in any event's results
(not the intersection) — that is what makes partial credit possible: a video that
matches only some events is still solved and scored on its matched fraction.

Video RANKING is a separate concern from candidate GENERATION. The BTC rules define
TRAKE as two distinct stages — stage 1 retrieves ONE video for the WHOLE event chain,
stage 2 aligns frames per event WITHIN that video. Ranking candidate videos by
per-event (matched_count, sim_sum) conflates the two: a video whose events split
weakly across 3/4 candidate lists beats a video that is a strong whole-chain match
but only seeded 1 event's list, because stage 2's metric was pressed into stage 1's
job.

Stage 1's rank signal is best-rank(v) = the BEST (lowest) rank a video reaches in
ANY single event's candidate list — not the best raw score. Raw cosine scores are
not comparable across different event sub-queries (a short/vague sub-query yields
uniformly high, non-discriminative scores that would unfairly inflate a video's
max); rank position within a list is scale-invariant and doesn't have that flaw.
Computed straight from ``search_events``'s existing per-event candidates (each
event's hits already arrive score-sorted, so a video's first key-insertion order
in its dict IS its rank), zero extra search calls — see ``video_scores`` below and
``aggregate_sequences``'s use of it.
"""
from __future__ import annotations

from app.core.logger import get_logger
from app.core.retrieval_deps import RetrievalDeps
from app.schema.trake import CandidateFrame, TrakeHit
from app.service.trake.event_decomposer import decompose
from app.service.trake.per_event_searcher import search_events
from app.service.trake.sequence_aggregator import aggregate_sequences
from app.service.trake.trake_solver import dp_solve_partial

log = get_logger(__name__)


async def trake_solve(
    query: str,
    deps: RetrievalDeps,
    top_k: int = 100,
    event_en: list[str] | None = None,
    variant_per_video: int | None = None,
    rank_key: str | None = None,
    pham_vi: list[str] | None = None,
) -> tuple[list[TrakeHit], int, list[str], list[str]]:
    """Solve a TRAKE query. Returns (ranked hits, n_events, event descriptions, EN used).

    The fourth element mirrors ``event_texts`` (E1..En order): the EN translation each
    event's dense search ACTUALLY ran with — a pin from ``event_en`` wins, else the
    engine's own VN→EN bridge output, empty when the bridge failed or was skipped.
    The UI echoes this list so the operator can see (and pin back) what the engine
    understood per event.

    ``event_en``, when its length matches the decomposed event count, pins each
    event's EN translation (mirrors KIS's ``dense_en``) so per-event search skips
    its own VN→EN LLM call — used by the eval harness's frozen-EN arm to keep
    repeated TRAKE measurements reproducible instead of drawing a fresh live
    translation every run.

    ``variant_per_video``, when set, overrides ``settings.trake_variant_per_video``
    for this request only — lets the eval harness sweep it without a server restart
    per value (phien-ban-giao mục 13.4/15.2: measured 2026-08-09 on the real BTC
    fractional scorer, not raw rank — m in {3,5,10} tie and beat the uncapped
    default; m=5 is the production default, the plateau's center).

    ``rank_key`` picks stage 1's sort key for this request only — ``None``/``"best_rank"``
    keeps the shipped behaviour, ``"coverage"`` ranks by matched events first (see
    ``aggregate_sequences``). Another eval-only knob, same wiring as
    ``variant_per_video``.
    """
    settings = deps.settings
    events = await decompose(settings, query)
    n_events = len(events)
    # Mô tả VN từng sự kiện (E1, E2, …) — trước giờ bị drop sau khi search, dù UI rà chuỗi
    # cần đúng văn bản từng bước để tra lẻ KIS sự kiện lệch mà không phải gõ lại tay.
    event_texts = [e.description for e in events]
    if n_events == 0:
        return [], 0, [], []
    if event_en is not None and len(event_en) == n_events:
        for event, en in zip(events, event_en, strict=False):
            event.en_queries = [en]

    per_event, events_en = await search_events(events, deps, settings.trake_k_per_event,
                                               pham_vi=pham_vi)

    # Stage 1 (BTC rules 1.3): rank candidate videos by the WHOLE event chain, using
    # best-rank (scale-invariant), not best raw score — see module docstring. Each
    # event's hits arrive score-sorted, so a video's key-insertion position in its
    # event_dict IS its rank within that event's list (1-based).
    best_rank: dict[str, int] = {}
    for event_dict in per_event:
        for rank, video_id in enumerate(event_dict.keys(), start=1):
            if rank < best_rank.get(video_id, rank + 1):
                best_rank[video_id] = rank
    # aggregate_sequences sorts by -video_scores descending, so encode "lower rank is
    # better" as a negative score (rank 1 -> -1, the largest/best value in that sort).
    video_scores: dict[str, float] = {vid: -rank for vid, rank in best_rank.items()}

    candidate_videos: set[str] = set()
    for event_dict in per_event:
        candidate_videos.update(event_dict.keys())
    if not candidate_videos:
        log.warning("trake: no candidate videos for any event", query=query)
        return [], n_events, event_texts, events_en

    sequences = []
    per_event_by_video: dict[str, list[list[CandidateFrame]]] = {}
    for video_id in candidate_videos:
        video_per_event = [event_dict.get(video_id, []) for event_dict in per_event]
        per_event_by_video[video_id] = video_per_event
        sequences.append(
            dp_solve_partial(
                video_per_event,
                time_min=settings.trake_time_min,
                time_max=settings.trake_time_max,
                decay_alpha=settings.trake_decay_alpha,
            )
        )

    hits = aggregate_sequences(
        sequences,
        per_event_by_video,
        top_k=top_k,
        variant_budget=settings.trake_variant_budget,
        video_scores=video_scores,
        variant_per_video=(
            variant_per_video if variant_per_video is not None else settings.trake_variant_per_video
        ),
        rank_key=rank_key or "best_rank",
    )

    # Attach a per-frame keyframe URL so the UI can render each event's image
    # (resolve the on-disk seq via the repo; non-local stores may return None).
    presigned = getattr(deps.minio_repo, "presigned_url", None)
    if presigned:
        for hit in hits:
            hit.keyframe_urls = [presigned(hit.video_id, f) if f is not None else None for f in hit.frames]

    return hits, n_events, event_texts, events_en
