"""Per-event candidate search — reuse the KIS subroutine, group hits by video.

For each sub-event we run KIS (object filter OFF — measured harmful for KIS itself,
0.493->0.450 with it on; a short event fragment like "khoanh khac dau tien cat dau
hu" extracts weaker/noisier objects than a full query, so forcing it on per event
compounds that noise across N separate RRF fusions before the video even reaches
per-video DP alignment. BM25-text expansion OFF — it costs one extra LLM call per
event and is a no-op when ES is empty; the dense EN multi-query that drives recall
still runs via multi_query_n regardless) and bucket the returned keyframes by
video, ready for the per-video DP alignment.
"""
from __future__ import annotations

import asyncio

from app.controller.kis_controller import kis_search_with_applied
from app.schema.trake import CandidateFrame, SubEvent


async def search_events(
    events: list[SubEvent],
    deps,
    k_per_event: int = 50,
    pham_vi: list[str] | None = None,
) -> tuple[list[dict[str, list[CandidateFrame]]], list[str]]:
    """Return (per-event video mappings, per-event EN actually used).

    The EN list mirrors E1..En order: a pin (``event.en_queries``) wins; else the
    translation kis_search just ran; empty string when the EN bridge failed or was
    skipped — the UI echoes the empties instead of inventing one.

    ``pham_vi`` (chip phạm vi chủ đề) passed verbatim to every event's KIS run —
    the soft prefix boost applies per event, before the DP alignment sees ranks.
    """

    async def _search(event: SubEvent) -> tuple[dict[str, list[CandidateFrame]], str]:
        # task_type="trake" → each event is a visual scene (prior is visual-dominant), so the
        # routed fusion uses the TRAKE prior, not the default "kis".
        # A pin (event_en) or the LLM-decompose path may have already set en_queries →
        # pass it so THIS search skips its own translate/object-extract LLM calls. Empty
        # en_queries (the common case: marker-split with no pin) → pass None → kis_search
        # does the LLM translation itself (correctness preserved, just slower).
        en = event.en_queries or None
        hits, applied = await kis_search_with_applied(
            event.description,
            deps,
            top_k=k_per_event,
            use_object_filter=False,
            objects=event.objects if en else None,
            dense_queries=en,
            expand=False,  # BM25-text paraphrase off (no-op when ES empty, costs an LLM)
            task_type="trake",
            max_per_video=0,  # DP needs many same-video frames per event — disable the KIS-UI cap
            pham_vi=pham_vi,
        )
        en_da_dung = (en[0] if en else (applied.query_en or "")).strip()
        by_video: dict[str, list[CandidateFrame]] = {}
        for hit in hits:
            by_video.setdefault(hit.video_id, []).append(
                CandidateFrame(
                    video_id=hit.video_id,
                    frame_idx=hit.frame_idx,
                    pts_time=hit.pts_time,
                    score=hit.score,
                )
            )
        return by_video, en_da_dung

    ket_qua = list(await asyncio.gather(*[_search(ev) for ev in events]))
    return [kv for kv, _ in ket_qua], [en for _, en in ket_qua]
