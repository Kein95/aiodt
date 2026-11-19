"""AIC HCMC 2026 — FastAPI entry point.

Lifespan handles startup/shutdown of stores (Milvus, Mongo, ES, MinIO).
Routers registered in get_app(). Health check is the only endpoint live in Phase 0.
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from fastapi import Depends

from app.core.auth import require_auth
from app.core.auth import assert_jwt_secret_safe
from app.core.lifespan import shutdown_clients, startup_clients
from app.core.logger import get_logger, setup_logging
from app.core.settings import get_settings
from app.service import backup_hf
from app.router import (
    admin_router,
    auth_router,
    auto_router,
    health,
    history_router,
    keyframe_router,
    kis_router,
    phan_cong_router,
    qa_router,
    translate_router,
    trake_router,
    vkis_router,
)
from app.router import capabilities_router

setup_logging()
log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    log.info("startup", env=settings.environment, version=settings.version)
    # Refuse to run the login wall with the repo's placeholder JWT secret (forgeable tokens).
    assert_jwt_secret_safe(settings.auth_enabled, settings.auth_jwt_secret)
    # Phục hồi bảng phân công/nhật ký từ HF TRƯỚC khi router phục vụ request: token của
    # phiên cũ vẫn còn hiệu lực trên máy người dùng, request đầu tiên sau boot có thể là
    # một lần chốt — bảng lúc đó phải đã có sẵn đề + nhãn. Không có token HF thì no-op.
    backup_hf.khoi_phuc()
    backup_hf.bat_dau()
    await startup_clients(app, settings)
    try:
        yield
    finally:
        # Thứ tự: đẩy nốt dữ liệu phiên TRƯỚC khi tắt clients — sao lưu là việc duy nhất
        # quan trọng đúng lúc tắt, và nó chỉ là đọc tệp + upload, không đụng clients.
        backup_hf.dung_lai()
        await shutdown_clients(app)
        log.info("shutdown")


def get_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="AIC HCMC 2026 API",
        version=settings.version,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url=None,
    )
    # CORS gated by environment (IMP-1 P0 per code review).
    # Dev/staging: permissive for local UI iteration. Prod: explicit allowlist via settings.
    if settings.environment == "prod":
        allow_origins = settings.allowed_origins
        allow_credentials = True
    else:
        allow_origins = ["*"]
        allow_credentials = False  # cannot combine "*" + credentials (browser CORS rule)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=allow_credentials,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    # Public: health (tunnel probes), auth (login), keyframe (img tags can't send a
    # bearer header; frames aren't sensitive and path-traversal is blocked).
    # capabilities: non-sensitive infra info (which optional features are live).
    app.include_router(health.router, prefix="/api/v1")
    app.include_router(auth_router.router, prefix="/api/v1")
    app.include_router(keyframe_router.router, prefix="/api/v1")
    app.include_router(capabilities_router.router, prefix="/api/v1")
    # Gated: the expensive LLM/retrieval endpoints — one shared login token guards
    # all of them so the public tunnel can't be used to burn the LLM relay budget.
    gated = [Depends(require_auth)]
    app.include_router(kis_router.router, prefix="/api/v1", dependencies=gated)
    app.include_router(vkis_router.router, prefix="/api/v1", dependencies=gated)
    app.include_router(qa_router.router, prefix="/api/v1", dependencies=gated)
    app.include_router(trake_router.router, prefix="/api/v1", dependencies=gated)
    app.include_router(translate_router.router, prefix="/api/v1", dependencies=gated)
    app.include_router(history_router.router, prefix="/api/v1", dependencies=gated)
    app.include_router(admin_router.router, prefix="/api/v1", dependencies=gated)
    app.include_router(phan_cong_router.router, prefix="/api/v1", dependencies=gated)
    # Tien do batch /auto — POST nhan su kien tu tab, GET doc tu ben ngoai (gated nhu
    # nhung endpoint dat: dung ai cung ghi duoc du lieu rac vao guong tien do).
    app.include_router(auto_router.router, prefix="/api/v1", dependencies=gated)
    return app


app = get_app()
