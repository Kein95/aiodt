"""Authentication primitives for the login wall — zero external deps.

The public Cloudflare tunnel exposes the whole API, so the expensive LLM endpoints
(kis/qa/trake/vkis) are gated behind a session token. This module provides:

- pbkdf2 password hashing / verification (stdlib hashlib)
- HMAC-signed session tokens (HS256-style, stdlib hmac) — no PyJWT needed
- the ``require_auth`` FastAPI dependency + a user store loaded from auth/users.json

Secrets (JWT secret) come from settings/.env, never from git.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from pathlib import Path

import httpx
from fastapi import Header, HTTPException

from app.core.logger import get_logger
from app.core.settings import Settings, get_settings

log = get_logger(__name__)

_PBKDF2_ROUNDS = 200_000
# repo-root/auth/users.json — resolved off this file so CWD doesn't matter.
_USERS_FILE = Path(__file__).resolve().parents[2] / "auth" / "users.json"
_users_cache: dict[str, dict] | None = None


# ── password hashing (pbkdf2-sha256) ─────────────────────────────────────────
def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, _PBKDF2_ROUNDS)
    return f"{salt.hex()}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        salt_hex, dk_hex = stored.split("$")
        dk = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), _PBKDF2_ROUNDS)
        return hmac.compare_digest(dk.hex(), dk_hex)
    except Exception:  # noqa: BLE001 — malformed hash → auth fails
        return False


# ── HMAC-signed session token (compact JWT-lite, HS256) ───────────────────────
def _b64u(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _b64u_decode(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


# The JWT secret ships in the repo as a placeholder; signing real session tokens with it
# makes them forgeable. Keep this in sync with the `auth_jwt_secret` Field default in settings.
INSECURE_DEFAULT_JWT_SECRET = "dev-insecure-change-me"


def assert_jwt_secret_safe(auth_enabled: bool, secret: str) -> None:
    """Fail loud at startup if the login wall is ON but the JWT secret is the public default.

    The default secret is committed to the repo, so tokens signed with it are forgeable by
    anyone — on the public tunnel that unlocks the gated LLM endpoints. Local dev runs with
    auth_enabled=False (no wall, nothing to forge), so the default is allowed there.
    """
    if auth_enabled and secret == INSECURE_DEFAULT_JWT_SECRET:
        raise RuntimeError(
            "AUTH_JWT_SECRET is still the public default while auth is enabled — session "
            "tokens would be forgeable. Set AUTH_JWT_SECRET in .env, or AUTH_ENABLED=false for dev."
        )


def make_token(sub: str, secret: str, ttl_hours: int) -> str:
    payload = {"sub": sub, "exp": int(time.time()) + ttl_hours * 3600}
    body = _b64u(json.dumps(payload, separators=(",", ":")).encode())
    sig = _b64u(hmac.new(secret.encode(), body.encode(), hashlib.sha256).digest())
    return f"{body}.{sig}"


def verify_token(token: str, secret: str) -> dict | None:
    try:
        body, sig = token.split(".")
        expected = _b64u(hmac.new(secret.encode(), body.encode(), hashlib.sha256).digest())
        if not hmac.compare_digest(sig, expected):
            return None
        payload = json.loads(_b64u_decode(body))
        if payload.get("exp", 0) < time.time():
            return None
        return payload
    except Exception:  # noqa: BLE001 — any parse/format error → invalid token
        return None


# ── user store ────────────────────────────────────────────────────────────────
def load_users(force: bool = False) -> dict[str, dict]:
    """Return {username: {name, password}} from auth/users.json (cached)."""
    global _users_cache
    if _users_cache is not None and not force:
        return _users_cache
    users: dict[str, dict] = {}
    if _USERS_FILE.is_file():
        try:
            raw = json.loads(_USERS_FILE.read_text(encoding="utf-8"))
            for u in raw.get("users", []):
                users[u["username"].lower()] = u
        except Exception as exc:  # noqa: BLE001
            log.error("failed to load users file", path=str(_USERS_FILE), error=str(exc))
    else:
        log.warning("users file missing — login will reject everyone", path=str(_USERS_FILE))
    _users_cache = users
    return users


def find_user(username: str) -> dict | None:
    return load_users().get((username or "").strip().lower())


# ── FastAPI dependency ────────────────────────────────────────────────────────
def require_auth(authorization: str | None = Header(default=None)) -> dict:
    settings: Settings = get_settings()
    if not settings.auth_enabled:
        return {"sub": "anonymous"}
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token")
    payload = verify_token(authorization[7:], settings.auth_jwt_secret)
    if not payload:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    return payload
