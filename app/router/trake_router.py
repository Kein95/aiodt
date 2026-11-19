"""POST /trake/solve — ordered multi-event keyframe tracking."""
from __future__ import annotations

import time

from fastapi import APIRouter

from app.controller.trake_controller import trake_solve
from app.core.dependencies import RetrievalDepsDep
from app.core.heartbeat_response import nho_giot_json
from app.schema.trake import TrakeSolveRequest, TrakeSolveResponse

router = APIRouter(tags=["trake"])


# N su kien = N luot KIS chay song song (per_event_searcher), nen luot nay cong don nhanh
# nhat trong ba duong. `nho_giot_json` giu ket noi song qua tran 100s cua Cloudflare —
# xem app/core/heartbeat_response.py.
@router.post("/trake/solve", response_model=TrakeSolveResponse)
async def trake_solve_endpoint(req: TrakeSolveRequest, deps: RetrievalDepsDep):
    async def lam() -> TrakeSolveResponse:
        t0 = time.perf_counter()
        hits, n_events, event_texts, events_en = await trake_solve(
            query=req.query,
            deps=deps,
            top_k=req.top_k,
            event_en=req.event_en,
            variant_per_video=req.variant_per_video,
            rank_key=req.rank_key,
            pham_vi=req.pham_vi,
        )
        took_ms = (time.perf_counter() - t0) * 1000
        return TrakeSolveResponse(
            query=req.query,
            n_events=n_events,
            total=len(hits),
            took_ms=round(took_ms, 1),
            hits=hits,
            events=event_texts,
            events_en=events_en,
        )

    return await nho_giot_json(lam(), ten="trake/solve")
