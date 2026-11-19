"""MongoDB metadata store — resolves (video_id, frame_idx) -> pts_time.

Không dùng ở vòng sơ tuyển — docker-compose chỉ còn Elasticsearch, app chạy
LOCAL_PE_CORE=1 nên `build_local_pe_core_retrieval_deps()` dùng
`LocalPtsRepository` thay cho class này (xem app/core/retrieval_deps.py).
Giữ cho vòng chung kết nếu Mongo quay lại.

Implements the ``MetadataStore`` Protocol. Mongo's ``keyframe_index`` collection
holds ONE doc per video (``{"video_id", "n_keyframes", "keyframes":[{frame_idx,
pts_time, ...}]}``). We load a video's keyframe list once, flatten it to a
``{frame_idx: pts_time}`` map, and cache it in-process — so repeated pts_time
lookups for the same video are O(1) without extra round trips.

The pymongo client is SYNC, so async Protocol methods offload the blocking
``find_one`` to a worker thread via ``asyncio.to_thread``. All store access is
wrapped in try/except: a missing doc, a dead Mongo, or a malformed record
degrades to ``None`` / a partial dict — it never crashes the request path.
"""
from __future__ import annotations

import asyncio
from typing import Sequence

from app.core.logger import get_logger
from app.core.settings import Settings

log = get_logger(__name__)


class MongoRepository:
    """Per-keyframe pts_time resolution backed by MongoDB (cached per video)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client = None  # lazily constructed on first DB touch
        # video_id -> {frame_idx: pts_time}; populated once per video.
        self._cache: dict[str, dict[int, float]] = {}

    # -- internals -----------------------------------------------------------

    def _get_db(self):
        """Return the configured Mongo database, building the client lazily."""
        if self._client is None:
            from migration.common import get_mongo_client

            self._client = get_mongo_client(self._settings)
        return self._client[self._settings.mongo_db]

    def _load_video(self, video_id: str) -> dict[int, float]:
        """Load + cache a video's {frame_idx: pts_time} map (SYNC).

        Returns the cached map if present. On a missing doc or any store error
        an empty dict is cached and returned so we don't re-query a dead video.
        """
        cached = self._cache.get(video_id)
        if cached is not None:
            return cached

        mapping: dict[int, float] = {}
        try:
            from migration.common import MONGO_COLL_KEYFRAME_INDEX

            db = self._get_db()
            doc = db[MONGO_COLL_KEYFRAME_INDEX].find_one({"video_id": video_id})
            if doc:
                mapping = {
                    kf["frame_idx"]: kf["pts_time"]
                    for kf in doc.get("keyframes", [])
                    if "frame_idx" in kf and "pts_time" in kf
                }
            else:
                log.warning("mongo.keyframe_index.missing", video_id=video_id)
        except Exception as exc:  # noqa: BLE001 — degrade, never crash request
            log.warning(
                "mongo.load_video.error", video_id=video_id, error=str(exc)
            )
            mapping = {}

        self._cache[video_id] = mapping
        return mapping

    # -- MetadataStore Protocol ----------------------------------------------

    async def pts_time_for(
        self, video_id: str, frame_idx: int
    ) -> float | None:
        """Resolve one (video_id, frame_idx) -> pts_time, or None if unknown."""
        try:
            mapping = await asyncio.to_thread(self._load_video, video_id)
            return mapping.get(frame_idx)
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "mongo.pts_time_for.error",
                video_id=video_id,
                frame_idx=frame_idx,
                error=str(exc),
            )
            return None

    async def batch_pts_time(
        self, keys: Sequence[tuple[str, int]]
    ) -> dict[tuple[str, int], float]:
        """Resolve many (video_id, frame_idx) -> pts_time in one pass.

        Keys are grouped by video so each video's keyframe list is loaded at
        most once. Unresolved keys (missing video / frame) are skipped — the
        returned dict only contains successful resolutions.
        """
        result: dict[tuple[str, int], float] = {}
        if not keys:
            return result

        # Group frame indices by video so we load each video exactly once.
        by_video: dict[str, list[int]] = {}
        for video_id, frame_idx in keys:
            by_video.setdefault(video_id, []).append(frame_idx)

        for video_id, frame_indices in by_video.items():
            try:
                mapping = await asyncio.to_thread(self._load_video, video_id)
            except Exception as exc:  # noqa: BLE001
                log.warning(
                    "mongo.batch_pts_time.load_error",
                    video_id=video_id,
                    error=str(exc),
                )
                continue
            for frame_idx in frame_indices:
                pts = mapping.get(frame_idx)
                if pts is not None:
                    result[(video_id, frame_idx)] = pts

        return result
