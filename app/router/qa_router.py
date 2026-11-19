"""POST /qa/answer — visual Q&A over retrieved keyframes."""
from __future__ import annotations

import time

from fastapi import APIRouter

from app.controller.qa_controller import qa_answer, qa_answer_frame
from app.core.dependencies import RetrievalDepsDep
from app.core.heartbeat_response import nho_giot_json
from app.schema.qa import QaAnswerRequest, QaAnswerResponse

router = APIRouter(tags=["qa"])


# Duong CHAM nhat cua he: quat 50 khung qua VLM, do 05/08 la ~97s o concurrency 5 — sat
# tran 100s cua Cloudflare. `nho_giot_json` giu ket noi song de khong con 524; xem
# app/core/heartbeat_response.py. `response_model` giu lai cho OpenAPI: FastAPI tra thang
# Response ma khong xac thuc lai, nhung so do van hien trong tai lieu.
@router.post("/qa/answer", response_model=QaAnswerResponse)
async def qa_answer_endpoint(req: QaAnswerRequest, deps: RetrievalDepsDep):
    async def lam() -> QaAnswerResponse:
        t0 = time.perf_counter()
        # Ghim khung: người soi đã chọn đúng frame và chỉ cần đáp án CHO frame đó —
        # bỏ retrieval, một lần gọi VLM. Cùng schema response để frontend xử một đường.
        if req.video_id and req.frame_idx is not None:
            hits = await qa_answer_frame(
                query=req.query, deps=deps, video_id=req.video_id, frame_idx=req.frame_idx
            )
            query_en = None  # lượt ghim bỏ retrieval — không có bản dịch nào "đang được dùng"
        else:
            hits, query_en = await qa_answer(
                query=req.query, deps=deps, top_k=req.top_k, query_en=req.query_en,
                pham_vi=req.pham_vi,
            )
        took_ms = (time.perf_counter() - t0) * 1000
        return QaAnswerResponse(
            query=req.query, total=len(hits), took_ms=round(took_ms, 1), hits=hits,
            query_en=query_en,
        )

    return await nho_giot_json(lam(), ten="qa/answer")
