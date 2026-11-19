"""Anchor pairwise rerank — compare each candidate against the top-1 anchor.

Pairwise VLM judgments ("which keyframe matches the query better, A or B?") are
more stable than pointwise 1–10 scoring (less hallucination). To keep it O(N)
rather than O(N²), we fix the top-1 dense hit as the anchor (A) and battle every
other candidate (B) against it. Win counts re-order the list; the anchor's win
count is the number of challengers it beat, so it stays on top unless several
candidates beat it.

Each battle asks BOTH orders and promotes the challenger only when the two agree
— see ``_battle`` for the measurement that forced it. That doubles the call count,
which is why the whole cascade stays opt-in (``settings.kis_rerank``, default off).
"""
from __future__ import annotations

import asyncio
from typing import Mapping

from app.core.logger import get_logger
from app.service.rerank.cache import VlmCache
from app.service.search import channel_health
from app.service.vlm_concurrency import goi_vlm

log = get_logger(__name__)

# Process-wide VLM rerank cache (anchor+challenger image bytes + query → winner).
# Off the interactive hot path (rerank is opt-in); it amortizes the offline
# submission-pass reranker so turning it on doesn't re-pay the VLM cost on
# retries or in-process eval replay.
_VLM_CACHE = VlmCache()


def rank_by_wins(candidates: list, challenger_beats_anchor: Mapping[str, bool]) -> list:
    """Pure re-rank: challengers that beat the anchor move above it.

    ``candidates[0]`` is the anchor. ``challenger_beats_anchor`` maps each
    challenger's global_id → True if it beat the anchor. Result order:
    winners (kept in original/retrieval order) → anchor → losers (original order).
    Deterministic; avoids the anchor over-stickiness of a raw win-count sort.
    """
    if len(candidates) < 2:
        return list(candidates)
    anchor = candidates[0]
    winners = [c for c in candidates[1:] if challenger_beats_anchor.get(c.global_id)]
    losers = [c for c in candidates[1:] if not challenger_beats_anchor.get(c.global_id)]
    return [*winners, anchor, *losers]


async def pairwise_rerank(
    vision,
    blob_store,
    query: str,
    candidates: list,
    max_concurrency: int = 5,
    top_n: int = 50,
    cache: "VlmCache | None" = None,
) -> list:
    """Rerank the top-N candidates against the anchor via pairwise VLM calls.

    Degrades to the input order if the anchor image is unavailable. ``candidates``
    expose ``global_id``, ``video_id``, ``frame_idx`` and are pre-ranked (index 0
    = anchor).
    """
    cache = cache if cache is not None else _VLM_CACHE
    cands = list(candidates)[:top_n]
    if len(cands) < 2:
        return cands
    anchor = cands[0]
    try:
        anchor_img = await asyncio.to_thread(
            blob_store.get_keyframe_bytes, anchor.video_id, anchor.frame_idx
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("pairwise_anchor_fetch_failed", error=str(exc))
        # Degrade stays exactly as before (input order, unchanged) — this only
        # makes the failure VISIBLE: without it, a caller reading the returned
        # order can't tell "VLM confirmed this ranking" from "VLM never ran".
        channel_health.record_error("vlm_rerank", exc)
        anchor_img = None
    if not anchor_img:
        return cands

    sem = goi_vlm(max_concurrency)
    had_error = False  # any battle raising flips this; a later clean battle must not paper over it
    undecided = 0  # judge replied, but not with a readable A/B

    async def _hoi(first: bytes, second: bytes) -> str:
        """One judgment, cached on (first+second bytes, query).

        Length-prefix the first image so a shifted (first,second) byte boundary can't
        collide — and so the swapped order gets its OWN cache entry, which the two-way
        vote below depends on.
        """
        ck = VlmCache.key(len(first).to_bytes(8, "big") + first + second, query)
        v = cache.get(ck)
        if v is None:
            v = await vision.rerank_pairwise(first, second, query)
            cache.put(ck, v)
        return v

    async def _battle(cand) -> tuple[str, bool]:
        nonlocal had_error, undecided
        async with sem:
            try:
                img = await asyncio.to_thread(
                    blob_store.get_keyframe_bytes, cand.video_id, cand.frame_idx
                )
                if not img:
                    return cand.global_id, False
                # TWO-WAY VOTE. Asking once lets the judge answer from position rather than
                # content: measured 2026-08-18 on 12 real pairs at temperature 0, re-asking
                # the SAME pair with the images swapped returned the same side 4 times out
                # of 12 — a third of all comparisons decided by which image came first.
                # Both directions of the bias showed up (two pairs always picked the first
                # image, two always the second), so it is not a constant the ranking could
                # absorb; it is noise, and a challenger "wins" on a coin flip.
                #
                # A challenger is promoted only when both orders agree it is better. Costs
                # 2x the calls. Disagreement means the judge could not tell, and the anchor
                # keeps its place — the same outcome as a lost battle, which is the safe
                # default for a rank-1 slot worth a fifth of the query.
                xuoi = await _hoi(anchor_img, img)
                nguoc = await _hoi(img, anchor_img)
                if not xuoi or not nguoc:  # "" = judge answered, but not with a readable A/B
                    undecided += 1
                return cand.global_id, (xuoi == "B" and nguoc == "A")
            except Exception as exc:  # noqa: BLE001
                log.warning("pairwise_battle_failed", global_id=cand.global_id, error=str(exc))
                # Degrade stays "challenger loses" (unchanged) — just record that the
                # VLM call itself failed, so a provider outage shows up in /health
                # instead of looking identical to "every challenger lost fairly".
                had_error = True
                channel_health.record_error("vlm_rerank", exc)
                return cand.global_id, False

    outcomes = await asyncio.gather(*[_battle(c) for c in cands[1:]])
    wins = sum(1 for _, won in outcomes if won)
    # A judge that never lets a challenger win reorders nothing, which is exactly what a
    # judge that is never really asked looks like. Both were invisible before: the run of
    # 2026-08-10 reordered 0 of 211 queries with this channel reporting healthy. Log the
    # shape of the verdicts so the next run says which one happened.
    if undecided or not wins:
        log.warning(
            "pairwise_verdicts_degenerate",
            battles=len(outcomes), wins=wins, undecided=undecided, query=query[:80],
        )
    # Only report healthy if EVERY battle actually ran clean — one failed battle must
    # keep the channel flagged broken, not get overwritten by the next battle's ok.
    # Count WINS, not battles: "ran 29 comparisons" was true on every silent run.
    if not had_error:
        channel_health.record_ok("vlm_rerank", wins)
    return rank_by_wins(cands, dict(outcomes))
