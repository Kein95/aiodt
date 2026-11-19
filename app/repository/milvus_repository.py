"""Milvus dense-vector searcher — concrete :class:`DenseSearcher` impl.

Không dùng ở vòng sơ tuyển — docker-compose chỉ còn Elasticsearch, app chạy
LOCAL_PE_CORE=1 nên `build_local_pe_core_retrieval_deps()` không tạo class
này (xem app/core/retrieval_deps.py). Giữ cho vòng chung kết nếu Milvus
quay lại.

Wraps the SYNC pymilvus ``MilvusClient`` (built lazily via
``migration.common.get_milvus_client``) and exposes an async ``search`` that
offloads the blocking call onto a worker thread with ``asyncio.to_thread``.

Graceful degradation: a missing collection or any client error logs a warning
and returns ``[]`` so the request path never crashes.
"""
from __future__ import annotations

import asyncio
from typing import Sequence

from app.core.logger import get_logger
from app.core.settings import Settings
from app.schema.agent import RankerHit

log = get_logger(__name__)


class MilvusRepository:
    """Vector ANN search over a Milvus collection (IP metric, HNSW index)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        # Lazy: the pymilvus client (and its heavy import) is built on first use
        # so module import stays soft-dep-free for smoke tests.
        self._client = None

    def _get_client(self):
        """Build + cache the sync MilvusClient on first call."""
        if self._client is None:
            from migration.common import get_milvus_client

            self._client = get_milvus_client(self._settings)
        return self._client

    def _sync_search(
        self,
        collection: str,
        query_vector: Sequence[float],
        top_k: int,
        ef: int,
        source: str,
    ) -> list[RankerHit]:
        """Blocking pymilvus search — runs inside a worker thread.

        IP metric means higher distance == more similar; we surface it as-is in
        ``RankerHit.score``. Returns ``[]`` on missing collection / any error.
        """
        client = self._get_client()

        # Skip the call entirely if the collection isn't there yet.
        if not client.has_collection(collection):
            log.warning("milvus.collection_missing", collection=collection)
            return []

        search_params = {"metric_type": "IP", "params": {"ef": ef}}
        results = client.search(
            collection_name=collection,
            data=[list(query_vector)],
            limit=top_k,
            search_params=search_params,
            output_fields=["video_id", "frame_idx"],
        )

        # Single query -> outer index 0 holds the per-query hit list.
        hits = results[0] if results else []
        out: list[RankerHit] = []
        for i, res in enumerate(hits):
            entity = res.get("entity", {})
            out.append(
                RankerHit(
                    global_id=res["id"],
                    video_id=entity["video_id"],
                    frame_idx=int(entity["frame_idx"]),
                    score=float(res["distance"]),
                    rank=i,
                    source=source,
                )
            )
        return out

    async def search(
        self,
        collection: str,
        query_vector: Sequence[float],
        top_k: int = 300,
        ef: int = 128,
        source: str = "dense",
    ) -> list[RankerHit]:
        """Return top_k nearest keyframes as RankerHit (score = IP similarity)."""
        try:
            return await asyncio.to_thread(
                self._sync_search, collection, query_vector, top_k, ef, source
            )
        except Exception as exc:  # noqa: BLE001 — degrade, never crash request path
            log.warning(
                "milvus.search_failed",
                collection=collection,
                source=source,
                error=str(exc),
            )
            return []

    def _sync_get_vector(self, collection: str, global_id: str) -> list[float] | None:
        """Blocking pymilvus point-get by primary key — runs inside a worker thread.

        The collection PK is ``global_id`` (VARCHAR, auto_id=False) and the stored
        vector field is ``embedding`` (verified in migration/common.py). Returns None
        when the collection is absent or the id is not found.
        """
        client = self._get_client()
        if not client.has_collection(collection):
            log.warning("milvus.collection_missing", collection=collection)
            return None
        rows = client.get(
            collection_name=collection,
            ids=[global_id],
            output_fields=["embedding"],
        )
        return list(rows[0]["embedding"]) if rows else None

    async def get_vector(self, collection: str, global_id: str) -> list[float] | None:
        """Fetch a keyframe's stored embedding by global_id (for similar-search). None if absent."""
        try:
            return await asyncio.to_thread(self._sync_get_vector, collection, global_id)
        except Exception as exc:  # noqa: BLE001 — degrade, never crash request path
            log.warning(
                "milvus.get_vector_failed",
                collection=collection,
                global_id=global_id,
                error=str(exc),
            )
            return None
