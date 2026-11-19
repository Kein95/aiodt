"""TRAKE partial-credit DP solver — pure, no I/O.

Given a video's candidate keyframes per ordered event, find the alignment that
matches as many events as possible in chronological order. This is a longest
weighted *increasing chain* over candidate nodes:

- A chain visits events in strictly increasing order (events may be skipped —
  that is exactly the partial-credit / union semantics: a video need not have a
  candidate for every event).
- Consecutive matched frames must be in chronological order (frame_idx strictly
  increasing) and, when both pts_time are known, within ``[time_min, time_max]``
  seconds of each other.
- The objective maximizes matched_count first, then summed similarity (tie
  break), which mirrors the BTC R-score (matched / N) while ranking ties sensibly.

Events with no candidate for this video contribute nothing (forced skip). A
video that matches 3 of 5 events yields a length-3 chain → score 0.6, never 0.
"""
from __future__ import annotations

import math

from app.schema.trake import CandidateFrame, TrakeSequence


def _within_window(
    prev: CandidateFrame,
    cur: CandidateFrame,
    time_min: float,
    time_max: float,
) -> bool:
    """Chronological + temporal-window check between two matched frames.

    frame_idx must strictly increase (always available, monotonic with video
    time). The seconds window is applied only when both pts_time are known; if
    either is missing we fall back to frame-order only (best effort).
    """
    if cur.frame_idx <= prev.frame_idx:
        return False
    if prev.pts_time is None or cur.pts_time is None:
        return True
    delta = cur.pts_time - prev.pts_time
    return time_min <= delta <= time_max


def dp_solve_partial(
    per_event_candidates: list[list[CandidateFrame]],
    time_min: float = 1.0,
    time_max: float = 60.0,
    decay_alpha: float = 0.0,
) -> TrakeSequence:
    """Align one video's per-event candidates into the best chronological chain.

    Args:
        per_event_candidates: length N; entry i is the candidate list for event
            i in this video (possibly empty → event i can only be skipped).
        time_min, time_max: seconds window between consecutive matched frames.
        decay_alpha: temporal-proximity boost. 0 = off (every in-window transition
            counts its candidate score in full). >0 weights an added candidate's
            score by ``exp(-decay_alpha * Δt_seconds)`` so that, among chains
            matching the SAME number of events, the temporally tighter (more
            coherent) alignment wins the sim tie-break. Never changes matched_count
            → the BTC R-score (matched/N) is unaffected; only ties are reordered.

    Returns:
        TrakeSequence with ``frames`` (length N, None = skipped), matched_count,
        score = matched_count / N, and sim_sum. video_id is taken from any
        candidate; empty input → an all-skip sequence with score 0.
    """
    n_events = len(per_event_candidates)
    if n_events == 0:
        return TrakeSequence(video_id="", frames=[], matched_count=0, score=0.0)

    video_id = ""
    for cands in per_event_candidates:
        if cands:
            video_id = cands[0].video_id
            break

    # Flatten to nodes (event_idx, candidate). best[node] = (count, sim, backptr).
    nodes: list[tuple[int, CandidateFrame]] = [
        (i, cand)
        for i in range(n_events)
        for cand in per_event_candidates[i]
    ]
    if not nodes:
        return TrakeSequence(
            video_id=video_id, frames=[None] * n_events, matched_count=0, score=0.0
        )

    best_count: list[int] = [0] * len(nodes)
    best_sim: list[float] = [0.0] * len(nodes)
    back: list[int] = [-1] * len(nodes)

    for k, (i, cand) in enumerate(nodes):
        best_count[k] = 1
        best_sim[k] = cand.score
        back[k] = -1
        for p, (pi, pcand) in enumerate(nodes):
            if pi >= i:  # predecessor must be an EARLIER event in the chain
                continue
            if not _within_window(pcand, cand, time_min, time_max):
                continue
            cand_count = best_count[p] + 1
            # Temporal-proximity boost: weight this transition's added score by
            # exp(-α·Δt) when both pts_time are known, so tighter chains win ties.
            lam = 1.0
            if decay_alpha > 0.0 and pcand.pts_time is not None and cand.pts_time is not None:
                lam = math.exp(-decay_alpha * max(0.0, cand.pts_time - pcand.pts_time))
            cand_sim = best_sim[p] + cand.score * lam
            if (cand_count, cand_sim) > (best_count[k], best_sim[k]):
                best_count[k] = cand_count
                best_sim[k] = cand_sim
                back[k] = p

    # Terminal = node maximizing (count, sim); ties → earlier node (stable).
    terminal = max(
        range(len(nodes)),
        key=lambda k: (best_count[k], best_sim[k], -k),
    )

    frames: list[int | None] = [None] * n_events
    k = terminal
    while k != -1:
        i, cand = nodes[k]
        frames[i] = cand.frame_idx
        k = back[k]

    matched = best_count[terminal]
    return TrakeSequence(
        video_id=video_id,
        frames=frames,
        matched_count=matched,
        score=matched / n_events,
        sim_sum=best_sim[terminal],
    )
