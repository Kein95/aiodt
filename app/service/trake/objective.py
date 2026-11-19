"""TRAKE partial-credit objective — pure scoring against ground-truth ranges.

Mirrors the BTC R-score exactly:

    R = (1/N) * Σ_j  I( frame[j] is not None  ∧  s_j ≤ frame[j] ≤ e_j )

Used by the eval harness to score predicted sequences against labelled ranges.
"""
from __future__ import annotations

from typing import Sequence


def partial_credit_score(
    predicted_frames: Sequence[int | None],
    ground_truth_ranges: Sequence[tuple[int, int] | None],
) -> float:
    """Fraction of events whose predicted frame falls inside its GT range.

    Args:
        predicted_frames: one frame per event (None = the event was skipped).
        ground_truth_ranges: ``(start, end)`` inclusive per event (None = no GT).

    Returns:
        matched / N in [0, 1]. N is the number of ground-truth events.
    """
    n_events = len(ground_truth_ranges)
    if n_events == 0:
        return 0.0
    matched = 0
    for frame, rng in zip(predicted_frames, ground_truth_ranges):
        if frame is None or rng is None:
            continue
        start, end = rng
        if start <= frame <= end:
            matched += 1
    return matched / n_events
