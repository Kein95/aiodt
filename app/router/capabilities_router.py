"""GET /capabilities — lightweight infra-info endpoint (public, ungated).

Reports which optional retrieval capabilities are available at runtime so the
UI can enable/disable feature toggles without a separate config call. The check
is duck-typed against the live deps objects — no network calls are made.

Response schema (stable, additive-only):
  {
    "surrounding": bool,   // MinIO repo supports surrounding-frame lookup
    "similar":     bool,   // Dense repo supports get_vector (similar-frame search)
  }
"""
from __future__ import annotations

from fastapi import APIRouter

from app.core.dependencies import RetrievalDepsDep

router = APIRouter(tags=["capabilities"])


@router.get("/capabilities")
async def get_capabilities(deps: RetrievalDepsDep) -> dict[str, bool]:
    """Return which optional retrieval capabilities are live in this deployment."""
    return {
        # Surrounding-frame browsing: MinioRepository has surrounding() when
        # the frame manifest is present; LocalKeyframeUrlRepository omits it.
        "surrounding": callable(getattr(deps.minio_repo, "surrounding", None)),
        # Similar-frame search: MilvusRepository + LocalClipDenseSearcher both
        # expose get_vector() after the Phase-B interface addition.
        "similar": callable(getattr(deps.milvus_repo, "get_vector", None)),
    }
