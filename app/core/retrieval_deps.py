"""RetrievalDeps — the bundle of repositories + encoders the controllers need.

Built once at app startup (see app.core.lifespan) and exposed via DI
(app.core.dependencies.get_retrieval_deps). Construction is cheap: repositories
build their store clients lazily on first call, and encoders defer model loading
until first encode — so the app boots (and /health works) even with Milvus / ES
/ Mongo / MinIO down.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from app.core.settings import Settings

if TYPE_CHECKING:  # heavy/leaf imports only for type-checkers, never at runtime import
    from app.repository.elastic_repository import ElasticRepository
    from app.repository.milvus_repository import MilvusRepository
    from app.repository.minio_repository import MinioRepository
    from app.repository.mongo_repository import MongoRepository
    from app.service.encoder.clip_aggregator import ClipAggregator
    from app.service.encoder.visual_encoder import VisualEncoder
    from app.service.encoder.vn_text_encoder import VnTextEncoder


@dataclass
class RetrievalDeps:
    settings: Settings
    visual_encoder: "VisualEncoder"
    vn_text_encoder: "VnTextEncoder"
    clip_aggregator: "ClipAggregator"
    milvus_repo: "MilvusRepository"
    es_repo: "ElasticRepository"
    mongo_repo: "MongoRepository"
    minio_repo: "MinioRepository"


def build_retrieval_deps(settings: Settings) -> RetrievalDeps:
    """Construct repositories + encoders (all lazy — no network / model load yet)."""
    from app.repository.elastic_repository import ElasticRepository
    from app.repository.milvus_repository import MilvusRepository
    from app.repository.minio_repository import MinioRepository
    from app.repository.mongo_repository import MongoRepository
    from app.service.encoder.clip_aggregator import ClipAggregator
    from app.service.encoder.visual_encoder import VisualEncoder
    from app.service.encoder.vn_text_encoder import VnTextEncoder

    visual = VisualEncoder(settings)
    return RetrievalDeps(
        settings=settings,
        visual_encoder=visual,
        vn_text_encoder=VnTextEncoder(settings),
        clip_aggregator=ClipAggregator(settings, visual),
        milvus_repo=MilvusRepository(settings),
        es_repo=ElasticRepository(settings),
        mongo_repo=MongoRepository(settings),
        minio_repo=MinioRepository(settings),
    )


def build_local_retrieval_deps(settings: Settings) -> RetrievalDeps:
    """No-Docker variant: dense channel = in-memory CLIP-B/32 over BTC keyframe features.

    The CLIP corpus loads NOW (eager, ~seconds) so a missing dataset fails startup
    loudly instead of 503-ing per request. The dense searcher, pts lookup, and
    keyframe URL all read that one corpus; ES stays real but degrades to [] when down
    (bm25/object channels simply contribute nothing). The CLIP weights still load
    lazily on the first query encode.
    """
    from app.repository.elastic_repository import ElasticRepository
    from app.repository.local_clip_repository import (
        ClipCorpus,
        LocalClipDenseSearcher,
        LocalKeyframeUrlRepository,
        LocalPtsRepository,
    )
    from app.service.encoder.clip_text_encoder import ClipTextEncoder
    from app.service.encoder.local_clip_aggregator import LocalClipAggregator
    from app.service.encoder.vn_text_encoder import VnTextEncoder

    corpus = ClipCorpus(settings.local_index_group, settings.local_index_require_images)
    # One CLIP encoder serves KIS text queries AND VKIS clip-frame images (same 512-d space).
    clip = ClipTextEncoder(settings)
    return RetrievalDeps(
        settings=settings,
        visual_encoder=clip,
        vn_text_encoder=VnTextEncoder(settings),
        clip_aggregator=LocalClipAggregator(clip),
        milvus_repo=LocalClipDenseSearcher(corpus),
        es_repo=ElasticRepository(settings),
        mongo_repo=LocalPtsRepository(corpus),
        minio_repo=LocalKeyframeUrlRepository(corpus),
    )


def build_local_pe_core_retrieval_deps(settings: Settings) -> RetrievalDeps:
    """No-Docker PE-Core (1280-d) variant — same shape as the CLIP local path, higher dim.

    The dense channel is an in-memory PE-Core index over ``pe-core-features`` and
    the query encoder is the production open_clip PE-Core ``VisualEncoder`` (CPU):
    text + image embeddings land in the SAME 1280-d joint space as the keyframe
    features, so cosine search is meaningful. The dense searcher / pts / url repos
    are reused unchanged (dimension-agnostic). ES stays real but degrades to [] when
    down. Exists to measure whether PE-Core breaks the CLIP-B/32 recall ceiling.

    The PE-Core corpus loads NOW (eager, ~1s) so a missing ``pe-core-features`` dir
    fails startup loudly; the multi-GB PE-Core weights still load lazily on the first
    query encode.
    """
    from app.repository.elastic_repository import ElasticRepository
    from app.repository.local_clip_repository import (
        LocalClipDenseSearcher,
        LocalKeyframeUrlRepository,
        LocalPtsRepository,
    )
    from app.repository.local_pe_core_repository import PeCoreCorpus
    from app.service.encoder.local_clip_aggregator import LocalClipAggregator
    from app.service.encoder.visual_encoder import VisualEncoder
    from app.service.encoder.vn_text_encoder import VnTextEncoder

    corpus = PeCoreCorpus(settings.local_index_group, settings.local_index_require_images)
    # One PE-Core encoder serves KIS text queries AND VKIS clip-frame images (same 1280-d space).
    encoder = VisualEncoder(settings)
    return RetrievalDeps(
        settings=settings,
        visual_encoder=encoder,
        vn_text_encoder=VnTextEncoder(settings),
        clip_aggregator=LocalClipAggregator(encoder),
        milvus_repo=LocalClipDenseSearcher(corpus),
        es_repo=ElasticRepository(settings),
        mongo_repo=LocalPtsRepository(corpus),
        minio_repo=LocalKeyframeUrlRepository(corpus),
    )
