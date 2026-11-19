"""Startup / shutdown lifecycle for backend store clients.

Phase 0 stub: clients are placeholders. Phase 2 will populate them with
real Milvus / Mongo / ES / MinIO connections.
"""
import asyncio

from fastapi import FastAPI

from app.core.g0_gate import log_g0_snapshot
from app.core.logger import get_logger
from app.core.retrieval_deps import RetrievalDeps
from app.core.settings import Settings
from app.service import readiness

log = get_logger(__name__)


async def _warm_encoders(deps: RetrievalDeps) -> None:
    """Sequential visual -> vn_text warm-up (G1.2). Runs in a background task so
    startup doesn't block on it; each blocking encode call is pushed to a thread
    since the encoders hold a lock around torch forward passes."""
    readiness.mark_warming("visual_encoder")
    try:
        await asyncio.to_thread(deps.visual_encoder.encode_text, "khoi dong")
    except Exception as exc:  # noqa: BLE001 — reported via /ready, not a startup crash
        log.error("warm_encoders: visual_encoder failed", error=str(exc))
        readiness.mark_failed(f"visual_encoder: {exc}")
        return

    readiness.mark_warming("vn_text_encoder")
    try:
        await asyncio.to_thread(deps.vn_text_encoder.encode, "khoi dong")
    except Exception as exc:  # noqa: BLE001
        log.error("warm_encoders: vn_text_encoder failed", error=str(exc))
        readiness.mark_failed(f"vn_text_encoder: {exc}")
        return

    readiness.mark_ready()
    log.info("warm_encoders: ready")


async def _g0_refresh_loop(settings: Settings) -> None:
    """Chup lai snapshot G0 moi ttl/2 cho toi khi tat may.

    Chu ky bang nua han dung de mot lan chup truot (ES timeout) chua lam snapshot het han
    ngay. Moi loi deu bi nuot va thu lai o vong sau: tac vu nen nay chet la /ready do
    vinh vien — dung cai no sinh ra de tranh.
    """
    period = max(30, settings.g0_snapshot_ttl_s // 2)
    while True:
        try:
            await asyncio.to_thread(log_g0_snapshot, settings)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 — vong nen phai song qua moi loi
            log.warning("g0_refresh_loop: snapshot failed", error=str(exc))
        await asyncio.sleep(period)


async def startup_clients(app: FastAPI, settings: Settings) -> None:
    """Initialize store clients on app startup.

    Phase 0: no-op (no real connections yet). Phase 2 will:
      - connect pymilvus
      - init beanie + motor
      - init elasticsearch async client
      - init aioboto3 session for MinIO
    """
    app.state.settings = settings
    app.state.milvus_client = None
    app.state.mongo_client = None
    app.state.es_client = None
    app.state.minio_client = None

    # G0 gate (muc 5 viec #2): fire-and-forget, an unreachable ES cluster must not
    # delay /health from serving. Chup LAP LAI chu khong mot lan: mot snapshot luc boot
    # khong chung minh duoc ES con song 3 tieng sau, va /ready coi snapshot qua han la
    # chua san sang — khong co tac vu nay thi den se do vinh vien sau ttl (G1.3 muc 3).
    # Giu tham chieu tren app.state: task khong duoc tham chieu co the bi GC giua chung.
    app.state.g0_task = asyncio.create_task(_g0_refresh_loop(settings))

    # Build the retrieval bundle (repositories + encoders). Construction is lazy
    # — no store connection or model load happens here — so a down stack still
    # lets the app boot and serve /health + /docs. A leaf import failure is
    # logged and leaves retrieval_deps=None (endpoints then 503, app stays up).
    #
    # local_index swaps the Milvus-backed dense channel for an in-memory CLIP-B/32
    # index over BTC keyframe features, so KIS returns real results with no Docker.
    # local_pe_core does the same at 1280-d (PE-Core), to A/B the recall ceiling.
    try:
        if settings.local_pe_core:
            from app.core.retrieval_deps import build_local_pe_core_retrieval_deps

            app.state.retrieval_deps = build_local_pe_core_retrieval_deps(settings)
            log.info("startup_clients: local PE-Core index ready", group=settings.local_index_group)
        elif settings.local_index:
            from app.core.retrieval_deps import build_local_retrieval_deps

            app.state.retrieval_deps = build_local_retrieval_deps(settings)
            log.info("startup_clients: local CLIP index ready", group=settings.local_index_group)
        else:
            from app.core.retrieval_deps import build_retrieval_deps

            app.state.retrieval_deps = build_retrieval_deps(settings)
            log.info("startup_clients: retrieval_deps ready", environment=settings.environment)
    except Exception as exc:  # noqa: BLE001 — never block startup on retrieval wiring
        app.state.retrieval_deps = None
        log.error("startup_clients: retrieval_deps init failed", error=str(exc))
        return

    if settings.warm_encoder:
        readiness.mark_pending()
        # Fire-and-forget: /health must stay responsive while the model stack loads,
        # so warm-up runs alongside request serving rather than gating startup itself.
        asyncio.create_task(_warm_encoders(app.state.retrieval_deps))


async def shutdown_clients(app: FastAPI) -> None:
    """Cleanly close store clients on shutdown."""
    task = getattr(app.state, "g0_task", None)
    if task is not None:
        task.cancel()

    for attr in ("es_client", "milvus_client", "mongo_client", "minio_client"):
        client = getattr(app.state, attr, None)
        if client is not None and hasattr(client, "close"):
            try:
                await client.close()
            except Exception as exc:
                log.warning("shutdown: close failed", client=attr, error=str(exc))
