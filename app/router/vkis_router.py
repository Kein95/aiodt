"""POST /vkis/search — visual-clip KIS retrieval (multipart upload)."""
from __future__ import annotations

import os
import tempfile
import time

from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from app.controller.vkis_controller import vkis_search
from app.core.dependencies import RetrievalDepsDep
from app.schema.search_response import VkisSearchResponse

router = APIRouter(tags=["vkis"])

_MAX_BYTES = 25 * 1024 * 1024  # 25 MB upload guard (DoS protection)


@router.post("/vkis/search", response_model=VkisSearchResponse)
async def vkis_search_endpoint(
    deps: RetrievalDepsDep,
    file: UploadFile = File(...),
    top_k: int = Query(100),
) -> VkisSearchResponse:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="empty clip upload")
    if len(data) > _MAX_BYTES:
        raise HTTPException(status_code=413, detail="clip exceeds 25MB limit")

    top_k = min(max(top_k, 1), 200)
    suffix = os.path.splitext(file.filename or "clip.mp4")[1] or ".mp4"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        tmp.write(data)
        tmp.close()
        t0 = time.perf_counter()
        hits = await vkis_search(clip_path=tmp.name, deps=deps, top_k=top_k)
        took_ms = (time.perf_counter() - t0) * 1000
        return VkisSearchResponse(total=len(hits), took_ms=round(took_ms, 1), hits=hits)
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass
