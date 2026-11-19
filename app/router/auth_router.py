"""Auth endpoints for the login wall.

POST /auth/login  → verify username/password → issue a session token.
GET  /auth/me     → current user (requires a valid token).
GET  /auth/config → public: tells the SPA whether the login wall is on.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from app.core.auth import (
    find_user,
    make_token,
    require_auth,
    verify_password,
)
from app.core.logger import get_logger
from app.core.settings import get_settings
from app.service.history import nhat_ky_dang_nhap

router = APIRouter(tags=["auth"])
log = get_logger(__name__)


class LoginRequest(BaseModel):
    username: str
    password: str


@router.post("/auth/login")
async def login(body: LoginRequest, request: Request) -> dict:
    settings = get_settings()
    remoteip = request.client.host if request.client else None

    user = find_user(body.username)
    if not user or not verify_password(body.password, user.get("password", "")):
        # KHÔNG in/ghi chuỗi đã gõ: lệch một ô là mật khẩu nằm trong trường username, và cả
        # log lẫn nhật ký đều đọc được (nhật ký còn được /history/thong-ke trả cho cả nhóm).
        # Biết CÓ người không vào được, và từ máy nào, là đủ để xử lý giữa buổi.
        log.warning("login failed", ip=remoteip)
        nhat_ky_dang_nhap.ghi("", "", remoteip, thanh_cong=False)
        raise HTTPException(status_code=401, detail="Sai tài khoản hoặc mật khẩu")

    token = make_token(user["username"], settings.auth_jwt_secret, settings.auth_token_ttl_hours)
    log.info("login ok", username=user["username"], ip=remoteip)
    nhat_ky_dang_nhap.ghi(user["username"], user.get("name", ""), remoteip, thanh_cong=True)
    return {"token": token, "user": {"username": user["username"], "name": user.get("name", "")}}


@router.get("/auth/me")
async def me(payload: dict = Depends(require_auth)) -> dict:
    user = find_user(payload["sub"])
    return {"username": payload["sub"], "name": user.get("name", payload["sub"]) if user else payload["sub"]}


@router.get("/auth/config")
async def config() -> dict:
    settings = get_settings()
    return {"auth_enabled": settings.auth_enabled}
