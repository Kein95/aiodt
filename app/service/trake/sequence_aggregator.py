"""Cross-video TRAKE aggregation + CSV completion — pure, no I/O.

Takes per-video aligned sequences and produces the ranked top-K TrakeHits. Two
jobs:

1. Rank videos by (score, sim_sum, video_id) and keep top-K.
2. Complete each sequence for Codabench: BTC requires N integer frames per row
   (no None). A skipped event's None is replaced by that event's best candidate
   frame for the video (it scores 0 against GT — same outcome as a skip — but
   passes format validation). If an event has no candidate at all, we carry the
   nearest matched neighbour, falling back to 0.
3. Spend part of the 100-row budget on alternative frame combinations for the
   best videos, because only the best row counts and each event slot is judged
   on its own — see ``variant_rows``.
"""
from __future__ import annotations

from app.schema.trake import CandidateFrame, TrakeHit, TrakeSequence


def _best_candidate_frame(
    cands: list[CandidateFrame],
    lo: int | None = None,
    hi: int | None = None,
) -> int | None:
    """Highest-scoring candidate frame, restricted to ``[lo, hi]`` when either is given."""
    pool = [
        c for c in cands
        if (lo is None or c.frame_idx >= lo) and (hi is None or c.frame_idx <= hi)
    ]
    if not pool:
        return None
    return max(pool, key=lambda c: c.score).frame_idx


def complete_sequence(
    frames: list[int | None],
    per_event_candidates: list[list[CandidateFrame]],
) -> list[int]:
    """Replace None frames with a best-effort integer so the row is CSV-valid.

    A filled slot is restricted to the window between the frames already placed and the next
    matched frame. Without that window the filler is simply the event's best-scoring candidate,
    which can sit anywhere in the video and push the row out of temporal order — and a row whose
    frames jump backwards violates the submission format, even though the skipped slot scores
    zero either way. Matched frames are never moved; only the filler is constrained.
    """
    completed: list[int] = []
    for i, frame in enumerate(frames):
        if frame is not None:
            completed.append(frame)
            continue
        lo = completed[-1] if completed else None
        hi = next((f for f in frames[i + 1:] if f is not None), None)
        fill = _best_candidate_frame(per_event_candidates[i], lo, hi) if i < len(per_event_candidates) else None
        if fill is None:
            # No candidate fits the window (or the event had none at all) — carry a neighbour,
            # which is in order by construction.
            fill = lo if lo is not None else (hi if hi is not None else 0)
        completed.append(fill)
    return completed


def variant_rows(
    base: list[int],
    per_event_candidates: list[list[CandidateFrame]],
    limit: int,
) -> list[list[int]]:
    """Alternative frame combinations for ONE video, best-first, at most ``limit``.

    Every event slot is scored on its own and only the best of the submitted rows counts,
    so a row that fixes one slot while breaking another can never lose points. The DP emits
    a single combination, chosen for chain tightness — measured 2026-07-25 on the real
    competition bed, the gold frame frequently sits at candidate rank 47-159 within its
    video, i.e. present in the list but somewhere the DP will never pick. Those rows were
    the difference between the 0.233 we scored and the 0.433 the candidates allowed.

    Depth ``i`` takes each slot's i-th best candidate, keeping the base frame for slots that
    have run out, so the rows stay valid N-frame rows.

    The chosen frames are then sorted ascending, for two reasons. The submission format
    requires a row's frames to be in temporal order, and candidates are ranked by score,
    not by time, so taking one per slot yields an arbitrary order. Sorting also places the
    frames the way the events actually run: the events are defined in temporal sequence, so
    if the right frames are in the row at all, ascending order is what puts each one in the
    slot it belongs to.

    Two slots of the SAME row never take the same frame. The events run one after another and
    their gold windows are a handful of frames wide, so one frame can fall inside at most one
    event's window — pointing two slots at it means the second one scores 0 by construction,
    capping the row at (N-1)/N before it is even judged. When a slot's frame is already taken,
    it walks further down its own candidate list instead. Measured on the 20/08 submission,
    where this bit hard: 92/100 rows of p1-18 and 83/100 of p1-4 carried a repeated frame.
    """
    ranked = [sorted(c, key=lambda x: -x.score) for c in per_event_candidates]
    deepest = max((len(r) for r in ranked), default=0)
    out: list[list[int]] = []
    for depth in range(1, deepest):
        if len(out) >= limit:
            break
        taken: set[int] = set()
        chosen: list[int] = []
        for j in range(len(base)):
            pool = ranked[j] if j < len(ranked) else []
            # Slot j's depth-th best, skipping frames another slot of this row already holds.
            frame = next((c.frame_idx for c in pool[depth:] if c.frame_idx not in taken), None)
            if frame is None:
                # Out of candidates — keep the base frame, exactly as before. It may collide
                # with another slot, and that is the one case still allowed: the alternative
                # is inventing a frame no channel ever proposed.
                frame = base[j]
            chosen.append(frame)
            taken.add(frame)
        row = sorted(chosen)
        if row != base and row not in out:
            out.append(row)
    return out


def aggregate_sequences(
    sequences: list[TrakeSequence],
    per_event_by_video: dict[str, list[list[CandidateFrame]]],
    top_k: int = 100,
    variant_budget: int = 25,
    video_scores: dict[str, float] | None = None,
    variant_per_video: int | None = None,
    rank_key: str = "best_rank",
) -> list[TrakeHit]:
    """Rank video sequences and emit CSV-ready TrakeHits.

    Args:
        sequences: one aligned sequence per candidate video.
        per_event_by_video: ``video_id -> per_event_candidates`` (for completion).
        top_k: number of result rows to keep.
        variant_budget: how many of those rows may go to alternative frame combinations
            instead of new videos, spent from the top-ranked video downwards. The remaining
            rows still cover one video each, so deep cross-video recall survives.
        variant_per_video: caps how many of ``variant_budget`` a single video may take
            before the loop moves to the next video (default ``None`` = uncapped, i.e. the
            top-ranked video may spend the whole shared budget itself — unchanged
            behavior). A small cap spreads the same budget across more distinct videos
            ("horizontal" spend) instead of exhausting it "vertically" on the first one or
            two, at the cost of fewer alternate-frame attempts for the top video — see
            trake_controller / phien-ban-giao mục 13.3 for why this needs measuring by
            real fractional score (trake_partial), not row rank, before it becomes default.
        video_scores: whole-chain retrieval signal per video_id (BTC stage 1 — see
            trake_controller; currently negative best-rank, so higher = better still
            holds). Primary rank key: a video the whole query actually matches
            outranks one that only fragments matched. ``matched_count``/``sim_sum``
            (stage 2's per-event alignment) become the tie-break for videos stage 1 didn't
            score (or scored equally), not the primary key — stage 2 must not do stage 1's
            job. Omitted/empty → old per-event-only ranking (back-compat for callers that
            don't have a whole-query score).
        rank_key: which of the two keys leads the sort — ``"best_rank"`` (default, the
            behaviour every measured number so far was taken under) or ``"coverage"``,
            which promotes ``matched_count/N`` to primary and demotes best-rank to the
            tie-break. The arm exists because BTC scores TRAKE by j/N, i.e. by coverage,
            while our row order is decided by best-rank: a video at ``best_rank=1,
            matched 1/4`` currently outranks ``best_rank=2, matched 4/4``. U-CESE 2025
            (the winning entry) ranks by unique events covered, ties broken by
            similarity. The controller docstring rejects using stage-2 signals in stage 1
            because raw cosine scores aren't comparable across sub-queries — true of
            ``sim_sum``, but ``matched_count`` is a COUNT, scale-invariant exactly like
            rank, so that argument doesn't reach it. Measure before switching the
            default: row order also decides where the variant budget is spent.

    Returns:
        TrakeHit list, best-first; only videos that matched ≥1 event are kept. A video may
        occupy several consecutive rows (its DP row, then its variants).
    """
    video_scores = video_scores or {}
    matched = [s for s in sequences if s.matched_count > 0]
    if rank_key == "coverage":
        def key(s: TrakeSequence) -> tuple:
            return (-s.score, -video_scores.get(s.video_id, 0.0), -s.sim_sum, s.video_id)
    elif rank_key == "best_rank":
        def key(s: TrakeSequence) -> tuple:
            return (-video_scores.get(s.video_id, 0.0), -s.score, -s.sim_sum, s.video_id)
    else:
        # Loud, not a silent fall-back to the default: an arm that quietly scores the
        # default configuration reads as "the change did nothing" — the exact failure that
        # let a dead reranker be measured for two weeks.
        raise ValueError(f"rank_key khong hop le: {rank_key!r} (chi 'best_rank' | 'coverage')")
    matched.sort(key=key)

    hits: list[TrakeHit] = []
    budget_left = max(0, variant_budget)
    for seq in matched:
        if len(hits) >= top_k:
            break
        per_event = per_event_by_video.get(seq.video_id, [])
        completed = complete_sequence(seq.frames, per_event)
        pts_lookup = {
            c.frame_idx: c.pts_time
            for cands in per_event
            for c in cands
        }

        def _hit(frames: list[int], raw: list[int | None], variant: bool = False) -> TrakeHit:
            return TrakeHit(
                video_id=seq.video_id,
                frames=frames,
                raw_frames=raw,
                # Carried from the DP alignment: a variant is the same video, so its
                # partial-credit estimate is unchanged. Row order, not this field, ranks.
                # `is_variant` tells a reader the carried numbers describe the DP row,
                # not this one — a variant's own frames were never aligned.
                matched_count=seq.matched_count,
                score=seq.score,
                pts_times=[pts_lookup.get(f) for f in frames],
                is_variant=variant,
            )

        hits.append(_hit(completed, seq.frames))
        room = min(budget_left, top_k - len(hits))
        if variant_per_video is not None:
            room = min(room, variant_per_video)
        for frames in variant_rows(completed, per_event, room):
            hits.append(_hit(frames, list(frames), variant=True))
            budget_left -= 1
    return hits
