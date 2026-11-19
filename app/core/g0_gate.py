"""G0 gate (phien-ban-giao muc 5, viec #2): one best-effort log line right after startup,
showing per-ES-channel doc count + corpus video count + the exact commit this process runs.

Why: muc 7's rule is "moi bang phai kem commit hash - so video corpus - danh sach kenh ES",
and GET /health only reports an AGGREGATE elasticsearch doc count (see health_probes.py) --
it cannot show that captions/ocr cover 3.3% of the corpus while objects covers 100%, which is
exactly the gap that went unnoticed on local until someone counted files by hand. This makes
that visible on every boot, on whichever machine (local or Colab) actually runs the server,
without needing a second query against /health.

Never blocks or fails startup: runs as a fire-and-forget background task (same pattern as
_warm_encoders in lifespan.py), and each field reports its own failure reason on its own.
"""
from __future__ import annotations

import subprocess
import time
from functools import lru_cache
from pathlib import Path

from app.core.logger import get_logger
from app.core.settings import Settings

log = get_logger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ES_TIMEOUT_S = 5

# Last snapshot, kept in memory so GET /ready can answer "is retrieval alive?" without
# re-querying ES on every probe. Written once per boot by the fire-and-forget task in
# lifespan.py, read by the readiness endpoint. A log line alone could not stop the server
# from reporting healthy while every channel was empty, which is the whole failure this
# gate exists to catch.
_last_snapshot: dict | None = None

# The same 5 real ES indices health_probes.py sums into one aggregate count (see its
# docstring for why es_index_asr_video is excluded) — broken out per channel here.
_CHANNEL_INDEX_ATTRS = {
    "ocr": "es_index_ocr",
    "asr": "es_index_asr",
    "captions": "es_index_captions",
    "captions_dense": "es_index_captions_dense",
    "objects": "es_index_objects",
}


@lru_cache(maxsize=1)
def _git_sha() -> str | None:
    """Commit cua tien trinh nay — khong doi giua chung, nen chi hoi git MOT lan.

    Cache co y nghia tu khi G0 chup lai theo chu ky: khong cache thi moi lan refresh lai
    de mot tien trinh con `git rev-parse`.
    """
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=_REPO_ROOT,
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        log.warning("g0_gate: git_sha_unavailable", error=str(exc))
        return None


def _channel_stats(es, settings: Settings) -> dict[str, dict[str, int | None]]:
    """docs = raw row count (catches a totally empty/broken index). videos_covered =
    DISTINCT video_id in that channel — the metric muc 7 actually reports (its "captions
    29 / ocr 29" means 29 of 873 VIDEOS have any caption/ocr row, not 29 rows: raw doc
    counts here run in the hundreds of thousands even for a channel that starves most
    videos, because a covered video still contributes many keyframe-level rows)."""
    stats: dict[str, dict[str, int | None]] = {}
    for label, index_attr in _CHANNEL_INDEX_ATTRS.items():
        index_name = getattr(settings, index_attr)
        docs = videos_covered = None
        try:
            docs = es.count(index=index_name).get("count")
        except Exception as exc:  # noqa: BLE001 — missing index = "not ingested yet", not a crash
            log.warning("g0_gate: index_count_failed", channel=label, index=index_name, error=str(exc))
        try:
            resp = es.search(
                index=index_name, size=0,
                aggs={"n_videos": {"cardinality": {"field": "video_id"}}},
            )
            videos_covered = resp["aggregations"]["n_videos"]["value"]
        except Exception as exc:  # noqa: BLE001
            log.warning("g0_gate: video_coverage_failed", channel=label, index=index_name, error=str(exc))
        stats[label] = {"docs": docs, "videos_covered": videos_covered}
    return stats


def _corpus_video_count(es, settings: Settings) -> int | None:
    """Distinct video_id in the objects index — ES is the one store this architecture
    always has (see health_probes.py docstring), so this works regardless of which dense
    backend (local_pe_core / local_index / real Milvus) the process happens to be wired to."""
    try:
        resp = es.search(
            index=settings.es_index_objects, size=0,
            aggs={"n_videos": {"cardinality": {"field": "video_id"}}},
        )
        return resp["aggregations"]["n_videos"]["value"]
    except Exception as exc:  # noqa: BLE001
        log.warning("g0_gate: corpus_video_count_failed", error=str(exc))
        return None


class G0ConfigError(RuntimeError):
    """Khong doc duoc cau hinh de suy ra danh sach kenh bat buoc.

    Phai nem ra thay vi tra ve danh sach ngan hon: mot lan `except` nuot loi o day bien
    "khong doc duoc cau hinh" thanh "kenh do khong bat buoc", tuc **tu ha cong** dung luc
    he thong dang co van de. Readiness bat loi nay va tra ma loi, khong tra danh sach rong.
    """


def required_channels(settings: Settings) -> tuple[str, ...]:
    """Kenh nao DANG NAM TREN duong phuc vu — suy tu cau hinh, khong liet ke tay.

    /ready dung danh sach nay de quyet dinh 503. Viet cung "bo qua objects" thi dung HOM
    NAY (`KisSearchRequest.use_object_filter` mac dinh False nen kenh objects khong duoc goi)
    nhung no hop thuc hoa mot kenh chet: hom nao co bat mac dinh len, /ready van bao xanh
    voi objects rong — dung dieu G1.3 sinh ra de bat. Suy tu MOT nguon (cung ho voi A16:
    quant suy tu ngan sach duoc cap, khong tu mot hang so ben canh).

    Tu 13/08 nguon la **profile ship dong bang** (`app.core.ship_profile`), khong con la
    cau hinh song: cau hinh song chi duoc *doi chieu* voi profile (`profile_drift`). Doc
    thang cau hinh thi cong **di theo** cau hinh — ai doi mot mac dinh la danh sach bat
    buoc tu doi theo va cong van xanh.

    `settings` giu lai trong chu ky de goi khong phai biet nguon nam o dau.
    """
    del settings  # nguon la profile; tham so giu de khong pha chu ky cua nguoi goi
    try:
        from app.core import ship_profile  # lazy: tranh vong import

        return ship_profile.required_channels()
    except Exception as exc:  # noqa: BLE001 — doi sang loi co ten, khong nuot thanh danh sach ngan
        log.error("g0_gate: khong doc duoc profile ship", error=str(exc))
        raise G0ConfigError(f"ship_profile unreadable: {exc}") from exc


def profile_drift(settings: Settings) -> list[dict]:
    """Cau hinh song lech khoi profile o dau. Rong = khop."""
    try:
        from app.core import ship_profile  # lazy: tranh vong import

        return ship_profile.drift(settings)
    except Exception as exc:  # noqa: BLE001
        log.error("g0_gate: khong doi chieu duoc profile", error=str(exc))
        raise G0ConfigError(f"profile drift check failed: {exc}") from exc


def snapshot() -> dict | None:
    """Ket qua G0 gan nhat, hoac None khi phep do dau tien chua chay xong.

    None nghia la **chua biet**, va readiness phai coi "chua biet" la CHUA SAN SANG (503)
    cho toi lan G0 dau tien — khong phai den xanh. Truoc 13/08 no tra 200 trong cua so do:
    mot server vua len, moi kenh ES rong, van bao xanh cho bootstrap.
    """
    return _last_snapshot


def snapshot_age_s() -> float | None:
    """Tuoi cua snapshot theo giay. None khi chua co snapshot nao."""
    if not _last_snapshot:
        return None
    return max(0.0, time.time() - float(_last_snapshot.get("captured_at") or 0.0))


def log_g0_snapshot(settings: Settings) -> None:
    """Synchronous — call via asyncio.to_thread from a fire-and-forget task, never
    awaited directly in the startup critical path (an unreachable ES cluster must not
    delay the app from serving /health)."""
    global _last_snapshot
    commit = _git_sha()
    try:
        from migration.common import get_es_client  # lazy — same client health_probes.py uses

        es = get_es_client(settings).options(request_timeout=_ES_TIMEOUT_S)
        if not es.ping():
            raise ConnectionError("es.ping() returned False")
    except Exception as exc:  # noqa: BLE001 — ES unreachable: every channel/corpus field is None
        log.warning("g0_gate: es_unreachable", error=str(exc))
        _last_snapshot = {
            "commit": commit or "unknown", "n_videos_corpus": None,
            "channels": {k: None for k in _CHANNEL_INDEX_ATTRS}, "es_reachable": False,
            "captured_at": time.time(),
        }
        log.info(
            "g0_gate", commit=commit or "unknown", n_videos_corpus=None,
            channels=dict.fromkeys(_CHANNEL_INDEX_ATTRS, None),
        )
        return
    n_videos = _corpus_video_count(es, settings)
    channels = _channel_stats(es, settings)
    for label, s in channels.items():
        if n_videos and s["videos_covered"] is not None:
            s["pct_videos_covered"] = round(100 * s["videos_covered"] / n_videos, 1)
    _last_snapshot = {
        "commit": commit or "unknown", "n_videos_corpus": n_videos,
        "channels": channels, "es_reachable": True, "captured_at": time.time(),
    }
    log.info("g0_gate", commit=commit or "unknown", n_videos_corpus=n_videos, channels=channels)
