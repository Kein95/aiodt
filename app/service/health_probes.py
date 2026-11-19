"""Store probes for GET /health.

Only Elasticsearch exists in the current architecture — Milvus, MongoDB and
MinIO were dropped from docker-compose.yml and have never been stood up. Their
/health status is "absent" (not "error": they are not broken, they are simply
not part of this deployment).
"""
from __future__ import annotations

from app.core.logger import get_logger
from app.core.settings import Settings

log = get_logger(__name__)

# Real ES indices this app writes/reads (see Settings). es_index_asr_video is
# excluded on purpose — it has been empty since 31/07 (see settings.py) and is
# not part of the "real" doc count the UI should report.
_REAL_ES_INDICES = (
    "es_index_ocr",
    "es_index_asr",
    "es_index_captions",
    "es_index_captions_dense",
    "es_index_objects",
)

# /health is polled by the UI every 8s — keep the ES round trip short so a
# stalled/unreachable cluster never makes the liveness probe itself hang.
_ES_PROBE_TIMEOUT_S = 2


def probe_stores(settings: Settings) -> tuple[dict[str, str], dict[str, dict]]:
    """Return (stores, store_stats). stores keeps the 4-key /health contract."""
    stores = {"elasticsearch": "error", "milvus": "absent", "mongo": "absent", "minio": "absent"}
    store_stats: dict[str, dict] = {}

    try:
        from migration.common import get_es_client  # lazy — same client ElasticRepository uses

        es = get_es_client(settings).options(request_timeout=_ES_PROBE_TIMEOUT_S)
        # ping() swallows transport/API errors and reports them as a False RETURN, so calling it
        # for its exceptions alone painted the light green through a dead cluster.
        if not es.ping():
            raise ConnectionError("es.ping() returned False")
        stores["elasticsearch"] = "ok"
    except Exception as exc:  # connection error / timeout / cluster down → degrade, never raise
        log.warning("es_health_probe_failed", error=str(exc))
        store_stats["elasticsearch"] = {"indices": 0, "docs": 0, "error": str(exc)}
        return stores, store_stats

    # Counted separately, and deliberately allowed to fail on its own: a missing index
    # means "nothing ingested yet", not "the cluster is down". Folding this into the
    # liveness check above would paint the light red for a healthy empty cluster.
    try:
        # Liệt kê hết rồi lọc, KHÔNG hỏi đích danh: _cat/indices trả 404 cho cả lô
        # nếu chỉ một tên vắng mặt, mà captions_dense/objects thường chưa nạp.
        wanted = {getattr(settings, name) for name in _REAL_ES_INDICES}
        rows = [r for r in es.cat.indices(format="json", expand_wildcards="open")
                if r.get("index") in wanted]
        store_stats["elasticsearch"] = {
            "indices": len(rows),
            "docs": sum(int(r.get("docs.count") or 0) for r in rows),
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001 — stats are cosmetic; liveness already decided
        log.warning("es_index_stats_failed", error=str(exc))
        store_stats["elasticsearch"] = {"indices": 0, "docs": 0, "error": str(exc)}

    return stores, store_stats
