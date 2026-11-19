"""KIS retrieval endpoints.

Routes
------
POST /kis/search  — textual KIS retrieval with applied decomposition metadata
POST /kis/similar — find keyframes visually similar to a given global_id
POST /kis/objects — extract OIV4 object chips from a free-text query (fast path)
"""
from __future__ import annotations

import time

from fastapi import APIRouter

from app.controller.kis_controller import kis_search_with_applied
from app.controller.similar_controller import find_similar
from app.core.dependencies import RetrievalDepsDep
from app.core.heartbeat_response import nho_giot_json
from app.schema.search_request import KisObjectsRequest, KisSimilarRequest, KisSearchRequest
from app.schema.search_response import KisSearchResponse
from app.service.expansion.object_extractor import extract_objects_fast
from app.service.search.pham_vi import NHOM_PHAM_VI

router = APIRouter(tags=["kis"])


# Thuong ~9s, nhung rerank sau + mot tier VLM cham (do 05/08: 5,7s -> 22s moi call) day len
# rat xa. `nho_giot_json` chi doi cach tra loi khi luot chay qua 15s, nen duong nhanh khong
# he doi. Xem app/core/heartbeat_response.py.
@router.post("/kis/search", response_model=KisSearchResponse)
async def kis_search_endpoint(req: KisSearchRequest, deps: RetrievalDepsDep):
    async def lam() -> KisSearchResponse:
        t0 = time.perf_counter()
        # dense_en (pinned EN) → pre-supplied dense_queries → core skips the VN→EN LLM bridge.
        hits, applied = await kis_search_with_applied(
            query=req.query,
            deps=deps,
            top_k=req.top_k,
            use_object_filter=req.use_object_filter,
            expand=req.expand,
            objects=req.objects,
            time_range=req.time_range,
            text_boost=req.text_boost,
            dense_queries=[req.dense_en] if req.dense_en else None,
            multi_query_n=req.multi_query_n,
            kis_rerank=req.kis_rerank,
            kis_rerank_top_n=req.kis_rerank_top_n,
            max_per_video=req.max_per_video,
            expand_confidence_gate=req.expand_confidence_gate,
            en_bridge=req.en_bridge,
            caption_dense_en=req.caption_dense_en,
            facets=req.facets,
            query_en=req.query_en,
            pham_vi=req.pham_vi,
        )
        took_ms = (time.perf_counter() - t0) * 1000
        return KisSearchResponse(
            query=req.query,
            # EN THẬT lượt này: override của client (khi có) hoặc bản dịch engine
            # (applied.query_en; rỗng khi dịch bị bỏ/hỏng). getattr phòng khi caller
            # trả applied dạng dict thô (xem test_hop_dong_nho_giot_thuc_te).
            query_en=(req.query_en or "").strip() or getattr(applied, "query_en", ""),
            total=len(hits),
            took_ms=round(took_ms, 1),
            hits=hits,
            applied=applied,
            # Echo CHỈ khoá hợp lệ — client thấy đúng lực boost lượt này.
            pham_vi=[k for k in req.pham_vi if k in NHOM_PHAM_VI],
        )

    return await nho_giot_json(lam(), ten="kis/search")


@router.post("/kis/similar", response_model=KisSearchResponse)
async def kis_similar_endpoint(
    req: KisSimilarRequest, deps: RetrievalDepsDep
) -> KisSearchResponse:
    t0 = time.perf_counter()
    hits = await find_similar(req.global_id, deps, req.top_k)
    took_ms = (time.perf_counter() - t0) * 1000
    return KisSearchResponse(
        query=req.global_id,
        total=len(hits),
        took_ms=round(took_ms, 1),
        hits=hits,
        applied=None,
    )


@router.post("/kis/objects")
async def kis_objects_endpoint(
    req: KisObjectsRequest, deps: RetrievalDepsDep
) -> dict[str, list[str]]:
    """Extract OIV4 object labels from a free-text query using the fast expansion model.

    Returns ``{"objects": [...]}`` for direct consumption as UI chip suggestions.
    Degrades to ``{"objects": []}`` on any LLM failure.
    """
    objs = await extract_objects_fast(deps.settings, req.query)
    return {"objects": objs}
