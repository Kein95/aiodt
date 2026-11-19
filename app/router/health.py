"""GET /api/v1/health — liveness probe. Best-effort store pings.

Store status comes from app.service.health_probes.probe_stores: Elasticsearch is
pinged for real, Milvus/Mongo/MinIO report "absent" (not part of the current
architecture — see docker-compose.yml).
"""
import asyncio
import platform
from functools import lru_cache

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.core import g0_gate, ship_profile
from app.core.dependencies import SettingsDep
from app.service import readiness, vlm_identity
from app.service.health_probes import probe_stores
from app.service.search import channel_health

try:
    import psutil
except ImportError:
    psutil = None

router = APIRouter(tags=["health"])


@lru_cache(maxsize=1)
def _device() -> str:
    """Which accelerator this process encodes on — the same probe VisualEncoder uses.

    Cached because the hardware cannot change mid-process and /health is polled every
    15s by the UI. Torch is imported lazily (and tolerated absent) so a liveness probe
    never drags the heavy stack in, matching app/service/encoder/*.
    """
    try:
        import torch  # noqa: PLC0415 — lazy heavy import (see docstring)

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        return "unknown"


def _system_info() -> dict:
    """Collect real system info from the server running this process."""
    info = {
        "cpu": "unknown",
        "ram": "unknown",
        "gpu": _device(),
        "os": platform.system(),
        "storage": "unknown",
    }

    if psutil:
        try:
            cpu_info = platform.processor() or "unknown"
            cpu_count = psutil.cpu_count(logical=False) or psutil.cpu_count()
            info["cpu"] = f"{cpu_info} ({cpu_count} cores)" if cpu_count else cpu_info

            mem = psutil.virtual_memory()
            ram_gb = mem.total / (1024**3)
            info["ram"] = f"{ram_gb:.1f} GB"
            # Saturation, không chỉ tổng: sự cố 19/08 (GPU 97% làm health probe hết hạn)
            # chứng minh "còn trống bao nhiêu" là câu vận hành thật — tổng tĩnh không trả lời được.
            info["ram_percent"] = mem.percent

            disk = psutil.disk_usage('/')
            storage_gb = disk.total / (1024**3)
            info["storage"] = f"{storage_gb:.0f} GB"
            info["disk_percent"] = disk.percent
        except Exception:
            pass

    # GPU memory (CUDA only)
    try:
        import torch
        if torch.cuda.is_available():
            gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            info["gpu_memory"] = f"{gpu_mem:.1f} GB"
    except Exception:
        pass

    _gpu_saturation(info)

    return info


_nvml_ok = False


def _gpu_saturation(info: dict) -> None:
    """GPU util + VRAM đang dùng THẬT qua NVML (best-effort, không bao giờ raise).

    torch.cuda.memory_allocated chỉ thấy bộ nhớ process mình — stack B chạy vLLM/
    llama.cpp ở process riêng nên bỏ sót đúng phần chiếm nhiều nhất. NVML đọc trục
    GPU (đúng cho mọi process), độ nghiệp vi-giây, không cần subprocess như nvidia-smi.
    Không có GPU / thiếu gói thì bỏ qua — dashboard không được làm /health chết.
    """
    global _nvml_ok
    try:
        import pynvml  # noqa: PLC0415 — lazy, chỉ máy có GPU

        if not _nvml_ok:
            pynvml.nvmlInit()
            _nvml_ok = True
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        info["gpu_util_percent"] = int(util.gpu)
        info["gpu_mem_used_gb"] = round(mem.used / 1024**3, 1)
    except Exception:
        pass


@router.get("/health")
async def health(settings: SettingsDep) -> dict:
    sys_info = _system_info()
    stores, store_stats = probe_stores(settings)
    # `describe` hoi vLLM mot cau HTTP, co cache 60s ben trong — nhung /health bi UI goi moi
    # 15s, nen van day sang threadpool: mot lan cham 2s khong duoc phep dong bang event loop.
    models = await asyncio.to_thread(vlm_identity.describe, settings)
    return {
        "status": "ok",
        "version": settings.version,
        "environment": settings.environment,
        "device": sys_info["gpu"],
        "system": sys_info,
        # Bo ghim 29/08: `vlm_served_id` = ten server DANG phuc vu (app tu hoi /v1/models
        # de dinh tuyen — day la ten that); `vlm_served_name` chi con la caption_model (su
        # doan fallback khi khong hoi duoc); `vlm_repo` la trong so that khi engine khai
        # duoc root/model_path. Khong gop ba truong nay lam mot.
        "models": models,
        "stores": stores,
        "store_stats": store_stats,
        # Per-channel retrieval health: distinguishes a genuinely EMPTY ranker
        # (state=ok, hits=0) from one that is SILENTLY BROKEN (state=error) —
        # recorded as each ranker runs. Empty until the first search request.
        "channels": channel_health.snapshot(),
    }


def _dead_channels(g0: dict, required: tuple[str, ...]) -> list[str]:
    """Required channels that cannot serve: ES down, index missing, or zero rows.

    `required` is derived from the running configuration (g0_gate.required_channels), not
    listed here: a hardcoded list silently blesses whatever channel it leaves out, which
    is the exact failure this gate exists to catch.

    A count of None means the count query itself failed — that is not evidence of
    health, so it is treated the same as zero.
    """
    if not g0.get("es_reachable", False):
        return list(required)
    channels = g0.get("channels") or {}
    dead = []
    for name in required:
        stats = channels.get(name)
        if not stats or not stats.get("docs"):
            dead.append(name)
    return dead


@router.get("/ready")
async def ready(request: Request, settings: SettingsDep) -> JSONResponse:
    """Readiness gate: 200 CHI khi encoder da am VA truy xuat tra loi duoc.

    Bon duong server nay co the "song ma vo dung", ca bon deu tung hien la /health xanh:

      G1.2  encoder con lanh — cau that dau tien tra 94-117s tai model.
      G1.3  moi kenh ES rong (hoac ES chet) — tim kiem tra [] mai mai.
      G1.3  chua co snapshot G0 nao: **chua biet**, va chua biet thi CHUA san sang.
      G1.3  sai mode / thieu artifact: `retrieval_deps` khong dung duoc, hoac khong doc
            noi cau hinh de suy ra danh sach kenh bat buoc.

    Ba trang thai duoi deu **that bai dong** kem ma loi, khong bao gio thanh danh sach
    rong roi di qua cong. `/health` van 200 trong ca bon — chung khong phai su co may,
    chung la "chua nen nhan luu luong", va bootstrap doc /ready chu khong doc /health.
    """
    snap = readiness.snapshot()
    g0 = g0_gate.snapshot()
    age = g0_gate.snapshot_age_s()
    ttl = settings.g0_snapshot_ttl_s

    try:
        required = g0_gate.required_channels(settings)
        lech = g0_gate.profile_drift(settings)
    except g0_gate.G0ConfigError as exc:
        snap["retrieval"] = {"state": "config_error", "error_code": "required_channels_unreadable",
                             "detail": str(exc)}
        return JSONResponse(status_code=503, content=snap)

    if lech:
        # Cau hinh dang chay khac ban da chot. Diem do voi cau hinh nay khong so duoc voi
        # bat ky so neo nao, nen no khong duoc nhan luu luong cho toi khi ai do quyet dinh:
        # sua cau hinh ve, hoac doi profile mot cach co y thuc.
        snap["retrieval"] = {"state": "config_error", "error_code": "profile_drift",
                             "profile": ship_profile.profile(), "drift": lech}
        return JSONResponse(status_code=503, content=snap)

    if getattr(request.app.state, "retrieval_deps", None) is None:
        snap["retrieval"] = {"state": "config_error", "error_code": "retrieval_deps_missing",
                             "detail": "startup khong dung duoc retrieval_deps (sai mode / thieu artifact)",
                             "required_channels": list(required)}
        return JSONResponse(status_code=503, content=snap)

    if g0 is None:
        state, dead = "pending", []
    elif age is not None and age > ttl:
        # Snapshot chup luc boot khong chung minh duoc ES con song bay gio.
        state, dead = "stale", []
    else:
        dead = _dead_channels(g0, required)
        state = "degraded" if dead else "ok"

    snap["retrieval"] = {
        "state": state,
        "required_channels": list(required),
        "dead_channels": dead,
        "commit": (g0 or {}).get("commit"),
        "n_videos_corpus": (g0 or {}).get("n_videos_corpus"),
        "snapshot_age_s": None if age is None else round(age, 1),
        "snapshot_ttl_s": ttl,
        "profile": ship_profile.profile(),
    }
    ok = readiness.is_ready() and state == "ok"
    return JSONResponse(status_code=200 if ok else 503, content=snap)
