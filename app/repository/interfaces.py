"""Repository Protocol contracts — the read API the retrieval services depend on.

Concrete implementations live in
``app.repository.{milvus,elastic,mongo,minio}_repository``. Services type-hint
against these Protocols so they stay store-agnostic and unit-testable with fakes
(no running Milvus / ES / Mongo / MinIO needed for the pure logic tests).
"""
from __future__ import annotations

from typing import Protocol, Sequence

from app.schema.agent import RankerHit


class DenseSearcher(Protocol):
    """Vector ANN search over a Milvus collection."""

    async def search(
        self,
        collection: str,
        query_vector: Sequence[float],
        top_k: int = 300,
        ef: int = 128,
        source: str = "dense",
    ) -> list[RankerHit]:
        """Return top_k nearest keyframes as RankerHit (score = similarity)."""
        ...

    async def get_vector(self, collection: str, global_id: str) -> list[float] | None:
        """Fetch a keyframe's stored embedding by global_id (for similar-search). None if absent."""
        ...


class LexicalSearcher(Protocol):
    """BM25 + object lexical search over Elasticsearch indices."""

    async def bm25_search(
        self,
        text: str,
        indices: Sequence[str],
        top_k: int = 300,
        source: str = "bm25",
    ) -> list[RankerHit]:
        """Multi-index BM25 across transcripts / ocr / captions.

        Deliberately has no per-index boost: relative channel weight is decided
        downstream by the facet prior in ``weighted_rrf``, which consumes RANK,
        not score. A query-time boost could only change which docs enter the
        candidate pool, never the within-channel order fusion reads.
        """
        ...

    async def object_search(
        self,
        entities: Sequence[str],
        require_all: bool = True,
        top_k: int = 300,
        source: str = "object",
    ) -> list[RankerHit]:
        """Filter the `objects` index by OIV4 entity names (AND / OR)."""
        ...


class MetadataStore(Protocol):
    """MongoDB read access for per-keyframe metadata (pts_time resolution)."""

    async def pts_time_for(self, video_id: str, frame_idx: int) -> float | None:
        ...

    async def batch_pts_time(
        self, keys: Sequence[tuple[str, int]]
    ) -> dict[tuple[str, int], float]:
        """Resolve many (video_id, frame_idx) → pts_time in one round trip."""
        ...


class KeyframeBlobStore(Protocol):
    """MinIO access for keyframe JPEGs (presigned URL + raw bytes for VLM)."""

    def presigned_url(
        self, video_id: str, frame_idx: int, ttl: int = 3600
    ) -> str | None:
        ...

    def get_keyframe_bytes(self, video_id: str, frame_idx: int) -> bytes | None:
        ...
