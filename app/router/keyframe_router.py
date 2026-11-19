"""GET /keyframe/{video_id}/{seq} — serve a real keyframe JPG off disk.

Backs the ``keyframe_url`` the local CLIP index hands the frontend
(``/api/v1/keyframe/L21_V001/12``). ``seq`` is the 1-based keyframe position, which
is also the on-disk filename (``012.jpg``). Path-segment inputs are constrained so a
crafted ``video_id`` can't escape the keyframe root.
"""
from __future__ import annotations

import bisect
import csv
import io
import json
import math
import re
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from PIL import Image

from app.repository.local_clip_repository import (
    keyframe_jpg_path,
    kho_text_path,
    map_keyframes_path,
    media_info_path,
    media_info_root,
)

router = APIRouter(tags=["keyframe"])

_VIDEO_RE = re.compile(r"^[A-Za-z]\d+_V\d+$")  # e.g. L21_V001 — no slashes / dots / traversal

# ─── Media-info (YouTube metadata của BTC) ────────────────────────────────────
# Frontend dùng để gắn nút "nhảy tới đúng giây" trên YouTube từ khung đang soi.
# Cả hai nguồn là tệp tĩnh của BTC → cache trọn đời tiến trình là đủ.
_MEDIA_CACHE: dict[str, dict | None] = {}
# (frame_idx, pts_time, fps) đã sort theo frame_idx, nạp một lần mỗi video.
_PTS_CACHE: dict[str, tuple[list[int], list[float], float] | None] = {}


def youtube_id_from_watch(watch_url) -> str | None:
    m = re.search(r"[?&]v=([\w-]+)", str(watch_url or ""))
    return m.group(1) if m else None


def _doc_media_info(video_id: str) -> dict | None:
    path = media_info_path(video_id)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _doc_pts_rows(video_id: str) -> tuple[list[int], list[float], float] | None:
    path = map_keyframes_path(video_id)
    if not path.is_file():
        return None
    frames: list[int] = []
    pts: list[float] = []
    fps = 25.0
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                frames.append(int(row["frame_idx"]))
                pts.append(float(row["pts_time"]))
                fps = float(row.get("fps") or fps) or fps
            except (KeyError, ValueError):
                continue  # dòng dị dạng — bỏ đi, còn lại của video vẫn dùng được
    if not frames:
        return None
    return (frames, pts, fps)


def chon_pts(rows: tuple[list[int], list[float], float], frame_idx: int) -> tuple[float, float]:
    """(pts_time, fps) của frame gần NHẤT trong bảng map-keyframes.

    Hit từ công cụ tra có thể lệch vài khung so với bảng (khung lân cận, khung tay) —
    chọn hàng gần nhất chứ không trả rỗng, vì giây sai 0.2s vẫn hơn là không nhảy.
    """
    frames, pts, fps = rows
    i = bisect.bisect_left(frames, frame_idx)
    if i <= 0:
        return (pts[0], fps)
    if i >= len(frames):
        return (pts[-1], fps)
    return (pts[i] if frames[i] - frame_idx <= frame_idx - frames[i - 1] else pts[i - 1], fps)


def _near_keyframes(
    rows: tuple[list[int], list[float], float], at: float, so_luong: int = 3
) -> list[dict]:
    """Top-`so_luong` khung gần nhất mốc giây `at`, xếp theo |pts_time − at| tăng dần.

    CHỈ so sánh pts_time trong bảng — không quy đổi giây từ frame_idx/fps, vì khung tay
    hay bảng lệch fps sẽ làm phép chia ra giây sai. Bảng thật tăng đều theo pts, nhưng
    phòng thủ: sắp chỉ mục theo pts trước rồi bisect, lan hai phía lấy đủ số lượng.
    Mỗi dòng: {frame_idx, pts_time, leak_s} với leak_s = pts_time − at (dấu cho biết
    khung đứng trước hay sau mốc; làm tròn 2 số lẻ cho gọn payload).
    """
    frames, pts, _fps = rows
    thu_tu = sorted(range(len(pts)), key=lambda i: pts[i])
    pts_sap = [pts[i] for i in thu_tu]
    j = bisect.bisect_left(pts_sap, at)
    trai, phai = j - 1, j
    out: list[dict] = []
    while len(out) < so_luong and (trai >= 0 or phai < len(pts_sap)):
        if trai < 0:
            chon = phai
            phai += 1
        elif phai >= len(pts_sap):
            chon = trai
            trai -= 1
        elif at - pts_sap[trai] <= pts_sap[phai] - at:
            chon = trai  # hoà khoảng cách → lấy khung sớm hơn
            trai -= 1
        else:
            chon = phai
            phai += 1
        goc = thu_tu[chon]
        out.append(
            {
                "frame_idx": frames[goc],
                "pts_time": pts_sap[chon],
                "leak_s": round(pts_sap[chon] - at, 2),
            }
        )
    return out


def _at_hop_le(at: str | None) -> float | None:
    """`at` query param (luôn là chuỗi) → số giây hợp lệ, else None.

    Hợp lệ = parse được float, hữu hạn và >= 0. Sai/thiếu → None để endpoint trả
    body như cũ (không 422), client cũ không bị động tới.
    """
    if at is None:
        return None
    try:
        so = float(at)
    except (TypeError, ValueError):
        return None
    return so if math.isfinite(so) and so >= 0 else None


# Bảng ngược youtube_id → video_id, dựng MỘT lần từ toàn bộ tệp media-info (873 tệp
# JSON nhỏ, cache trọn đời tiến trình). Link YouTube người soi dán vào chỉ mang ID
# YouTube (Rzpw5WR7nAY), không mang mã L21_Vxxx — không có bảng này thì không quy
# ngược được. setdefault: hai video trùng ID YouTube thì video sort-trước thắng.
_BY_YT_CACHE: dict[str, str] | None = None


def _chi_muc_youtube() -> dict[str, str]:
    global _BY_YT_CACHE
    if _BY_YT_CACHE is None:
        idx: dict[str, str] = {}
        for path in sorted(media_info_root().glob("*.json")):
            try:
                meta = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue  # tệp hỏng — bỏ đi, các video còn lại vẫn tra được
            yid = youtube_id_from_watch(meta.get("watch_url"))
            if yid:
                idx.setdefault(yid, path.stem)
        _BY_YT_CACHE = idx
    return _BY_YT_CACHE


@router.get("/media-info/by-youtube/{youtube_id}")
async def media_info_by_youtube(youtube_id: str) -> dict:
    """Quy ngược link YouTube → mã video trong bộ đề.

    Người soi dán link YouTube kèm mốc giây (``...&t=128.5``) vào ô tra khung; link
    chỉ mang ID YouTube nên cần bảng ngược này ra mã L21_Vxxx, rồi UI gọi
    ``/media-info/{video_id}?at=<giây>`` như cũ để lấy khung gần nhất. Route này phải
    đăng ký TRƯỚC ``/media-info/{video_id}`` — không thì "by-youtube" bị nuốt vào
    tham số video_id và trả 400.
    """
    if not re.fullmatch(r"[\w-]{1,32}", youtube_id):
        raise HTTPException(status_code=400, detail="bad youtube id")
    vid = (await run_in_threadpool(_chi_muc_youtube)).get(youtube_id)
    if vid is None:
        raise HTTPException(status_code=404, detail="no video maps to this youtube id")
    return {"video_id": vid, "youtube_id": youtube_id}


@router.get("/media-info/{video_id}")
async def media_info(video_id: str, frame_idx: int | None = None, at: str | None = None) -> dict:
    """Siêu dữ liệu YouTube của một video + giây gần nhất của một frame.

    ``watch_url`` lấy từ media-info của BTC; khi có ``frame_idx`` thì tra thêm
    ``pts_time``/``fps`` từ map-keyframes để UI tính được mốc ``?t=<giây>s`` mà không
    cần tin trường timestamp của từng hit (không phải hit nào cũng mang theo).
    Khi có ``at=<giây>`` (≥0) thì trả thêm ``near_keyframes``: tối đa 3 khung gần mốc
    nhất theo |pts_time − at| kèm ``leak_s`` có dấu — để UI nhảy YouTube tới giây đúng
    mốc mà không cần khung nào trúng đúng 100%. ``at`` thiếu/sai → field vắng mặt.
    """
    if not _VIDEO_RE.match(video_id):
        raise HTTPException(status_code=400, detail="bad video id")
    if video_id not in _MEDIA_CACHE:
        _MEDIA_CACHE[video_id] = await run_in_threadpool(_doc_media_info, video_id)
    meta = _MEDIA_CACHE[video_id]
    if meta is None:
        raise HTTPException(status_code=404, detail="media-info not found")
    out = {
        "video_id": video_id,
        "youtube_id": youtube_id_from_watch(meta.get("watch_url")),
        "watch_url": meta.get("watch_url"),
        "title": meta.get("title"),
        "length": meta.get("length"),
    }
    if frame_idx is not None and frame_idx >= 0:
        if video_id not in _PTS_CACHE:
            _PTS_CACHE[video_id] = await run_in_threadpool(_doc_pts_rows, video_id)
        rows = _PTS_CACHE[video_id]
        if rows:
            pts, fps = chon_pts(rows, frame_idx)
            out["pts_time"] = pts
            out["fps"] = fps
    moc_giay = _at_hop_le(at)
    if moc_giay is not None:
        if video_id not in _PTS_CACHE:
            _PTS_CACHE[video_id] = await run_in_threadpool(_doc_pts_rows, video_id)
        rows = _PTS_CACHE[video_id]
        if rows:
            out["near_keyframes"] = _near_keyframes(rows, moc_giay)
    return out


_KHO_CACHE: dict[tuple[str, str], list[dict]] = {}


def _kho_docs(kenh: str, video_id: str) -> list[dict]:
    """Toàn bộ dòng JSONL của một kênh (ocr/captions/asr) cho một video, cache trọn đời."""
    key = (kenh, video_id)
    if key not in _KHO_CACHE:
        docs: list[dict] = []
        path = kho_text_path(kenh, video_id)
        if path.is_file():
            with path.open(encoding="utf-8") as f:
                for line in f:
                    try:
                        docs.append(json.loads(line))
                    except ValueError:
                        continue  # dòng hỏng — bỏ, phần còn lại của video vẫn dùng được
        _KHO_CACHE[key] = docs
    return _KHO_CACHE[key]


def _asr_segment_tai(docs: list[dict], pts_time: float) -> dict | None:
    """Segment ASR (cửa sổ 30s) chứa thời điểm `pts_time` của frame đang soi."""
    seg_cuoi = None
    for d in docs:
        for seg in d.get("segments") or []:
            try:
                bat = float(seg.get("start"))
                ket = float(seg.get("end"))
            except (TypeError, ValueError):
                continue
            seg_cuoi = {"bat_dau": bat, "ket_thuc": ket, "text": str(seg.get("text") or "").strip()}
            if bat <= pts_time < ket:
                return seg_cuoi
    # t nằm sau segment cuối (làm tròn pts) → trả segment cuối thay vì bỏ trống.
    return seg_cuoi


@router.get("/context-text/{video_id}")
async def context_text(video_id: str, frame_idx: int) -> dict:
    """Text CHÍNH XÁC THEO FRAME đang soi, mỗi kênh một mảng riêng.

    Nguồn là ``results/kho-l21-l30`` (kho text gốc của nhóm), không qua ES nên không có
    chuyện trộn text lân cận vào khung đang xem: OCR/caption khớp `frame_idx` tuyệt đối;
    ASR khớp segment 30s chứa `pts_time(frame)` — pts tra từ map-keyframes của BTC.
    Kênh trống = frame đó thật sự không có chữ, trả mảng rỗng/null để UI nói thẳng,
    KHÔNG thay bằng text của khung khác.
    """
    if not _VIDEO_RE.match(video_id):
        raise HTTPException(status_code=400, detail="bad video id")
    ocr = [
        {"frame_idx": int(d["frame_idx"]), "text": str(d.get("text") or "").strip()}
        for d in _kho_docs("ocr", video_id)
        if d.get("frame_idx") == frame_idx and str(d.get("text") or "").strip()
    ]
    caption = [
        {"frame_idx": int(d["frame_idx"]), "text": str(d.get("caption") or "").strip()}
        for d in _kho_docs("captions", video_id)
        if d.get("frame_idx") == frame_idx and str(d.get("caption") or "").strip()
    ]
    asr = None
    rows = _doc_pts_rows(video_id)
    if rows:
        pts, _fps = chon_pts(rows, frame_idx)
        seg = _asr_segment_tai(_kho_docs("asr", video_id), pts)
        if seg and seg["text"]:
            seg.update({"frame_idx": frame_idx, "pts_time": pts})
            asr = seg
    return {"video_id": video_id, "frame_idx": frame_idx, "ocr": ocr, "caption": caption, "asr": asr}


@router.get("/video/surrounding")
async def video_surrounding(
    video_id: str, center_frame: int, request: Request, count: int = 7, step_seconds: float = 1.5
) -> dict:
    """Real adjacent keyframes around (video_id, center_frame) for the filmstrip.

    Keyframe-adjacency (not fixed time-step) so every entry is a real on-disk frame.
    ``step_seconds`` is accepted for client compat but unused. Empty when the local
    index isn't built (e.g. Milvus mode) — caller degrades gracefully.
    """
    if not _VIDEO_RE.match(video_id):
        raise HTTPException(status_code=400, detail="bad video id")
    deps = getattr(request.app.state, "retrieval_deps", None)
    repo = getattr(deps, "minio_repo", None) if deps else None
    surrounding = getattr(repo, "surrounding", None)
    frames = surrounding(video_id, center_frame, max(1, min(15, count))) if surrounding else []
    return {"frames": frames}


def _thumbnail_jpeg(path: Path, width: int) -> bytes:
    """Downscaled JPEG for grid and filmstrip renders.

    The corpus stores 1280x720 frames at ~184 KB each, so one 50-hit result page is
    ~9 MB. Over the Cloudflare tunnel out of Colab that is the whole reason the grid
    crawls, and the bytes are wasted anyway: the cards render ~300 px wide, so most of
    what is downloaded gets decoded and thrown away.

    ``draft()`` asks libjpeg for a DCT-scaled decode (1/2, 1/4, 1/8 size), so the
    full-resolution bitmap is never built and the resize costs about a quarter of a
    plain decode. No server-side cache: the response is immutable and the browser
    already caches it, and 5 exam accounts is not enough repeat traffic to earn one.
    """
    with Image.open(path) as im:
        im.draft("RGB", (width, width))
        im.thumbnail((width, width * 2), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        im.convert("RGB").save(buf, "JPEG", quality=78)
    return buf.getvalue()


@router.get("/keyframe/{video_id}/{seq}")
async def get_keyframe(video_id: str, seq: int, w: int | None = None) -> Response:
    """Full-size frame, or a downscaled one when ``?w=`` is given.

    The lightbox wants the original; every grid and filmstrip wants a thumbnail. One
    URL serves both so ``image_url`` stays the single value the whole app passes around.
    """
    if not _VIDEO_RE.match(video_id) or seq < 1:
        raise HTTPException(status_code=400, detail="bad keyframe id")
    path = keyframe_jpg_path(video_id, seq)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="keyframe not found")
    # Keyframes are immutable (content addressed by video_id/seq) → cache hard so
    # scroll-back / re-query over the tunnel hits the browser cache, not the origin.
    # ``w`` is part of the URL, so every size caches as its own entry.
    headers = {"Cache-Control": "public, max-age=31536000, immutable"}
    if w is None:
        return FileResponse(path, media_type="image/jpeg", headers=headers)
    # Clamp rather than reject: a bad ``w`` should still show the operator a frame, and
    # an unbounded width is a memory lever for anyone who reaches the public tunnel.
    width = max(64, min(int(w), 1280))
    return Response(
        content=await run_in_threadpool(_thumbnail_jpeg, path, width),
        media_type="image/jpeg",
        headers=headers,
    )
