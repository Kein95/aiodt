"""MinIO blob store — presigned-URL access for keyframe JPEGs.

Không dùng ở vòng sơ tuyển — docker-compose chỉ còn Elasticsearch, app chạy
LOCAL_PE_CORE=1 nên `build_local_pe_core_retrieval_deps()` dùng
`LocalKeyframeUrlRepository` thay cho class này (xem app/core/retrieval_deps.py).
Giữ cho vòng chung kết nếu MinIO quay lại.

Concrete implementation of the ``KeyframeBlobStore`` Protocol. The boto3 S3
client is built lazily (mirrors ``migration.common.get_minio_client``) so a
missing ``boto3`` install never breaks ``python -c "import app.main"``.

Generating a presigned URL is a purely local signing operation (no network
round-trip), so the Protocol — and this method — are correctly synchronous.
"""
from __future__ import annotations

from app.core.logger import get_logger
from app.core.settings import Settings

log = get_logger(__name__)


class MinioRepository:
    """KeyframeBlobStore backed by a MinIO (S3-compatible) bucket.

    Object key layout (on-disk reality): ``f"{video_id}/{frame_idx:08d}.jpg"``
    — an 8-digit zero-padded ORIGINAL frame index under a per-video prefix.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        # Lazily constructed on first use so import stays dependency-soft.
        self._client = None

    def _get_client(self):
        """Return a cached boto3 S3 client, building it on first call."""
        if self._client is None:
            from migration.common import get_minio_client

            self._client = get_minio_client(self._settings)
        return self._client

    def _key(self, video_id: str, frame_idx: int) -> str:
        return f"{video_id}/{frame_idx:08d}.jpg"

    def presigned_url(
        self, video_id: str, frame_idx: int, ttl: int = 3600
    ) -> str | None:
        """Return a time-limited GET URL for one keyframe JPEG, or None.

        On any client / signing error we log a warning and return None so the
        request path degrades gracefully instead of raising.
        """
        key = self._key(video_id, frame_idx)
        try:
            client = self._get_client()
            return client.generate_presigned_url(
                "get_object",
                Params={
                    "Bucket": self._settings.minio_bucket_keyframes,
                    "Key": key,
                },
                ExpiresIn=ttl,
            )
        except Exception as exc:  # noqa: BLE001 — degrade, never crash request
            log.warning(
                "minio_presigned_url_failed",
                video_id=video_id,
                frame_idx=frame_idx,
                key=key,
                error=str(exc),
            )
            return None

    def get_keyframe_bytes(self, video_id: str, frame_idx: int) -> bytes | None:
        """Fetch the raw JPEG bytes for one keyframe (for VLM VQA), or None.

        VLM APIs need inline image bytes — a presigned URL pointing at
        an internal MinIO host isn't reachable from the provider. Returns None on
        any error so Q&A degrades gracefully.
        """
        key = self._key(video_id, frame_idx)
        try:
            client = self._get_client()
            resp = client.get_object(
                Bucket=self._settings.minio_bucket_keyframes, Key=key
            )
            return resp["Body"].read()
        except Exception as exc:  # noqa: BLE001 — degrade, never crash request
            log.warning(
                "minio_get_keyframe_failed",
                video_id=video_id,
                frame_idx=frame_idx,
                key=key,
                error=str(exc),
            )
            return None
