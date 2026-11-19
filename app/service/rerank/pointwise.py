"""Pointwise rerank — score each candidate frame against the query with a cross-encoder.

The alternative in this package, ``pairwise.py``, asks a CHAT model "which of these two
frames matches better, A or B?". That protocol drags two costs with it that exist only
because the judge speaks instead of scoring:

* a two-way vote, because a chat judge is biased by which image came first (measured
  18/08: 4 of 12 pairs flipped when swapped), doubling the call count;
* an anchor frame, because "better" needs something to be better THAN.

A score has no first and no second, and it is absolute, so both disappear. Per KIS query
at top-30 that is 58 generations x 2 images (~174k visual prefill tokens) down to 30 scores
x 1 image (~45k), on an 8B model instead of a 27B one.

The whole top-N goes in ONE request: vLLM's score endpoint takes ``text_2`` as a LIST and
returns one score per element (verified 19/08 against Qwen3-VL-Reranker-8B on :18002).

Degrades to the input order on any failure — the same contract as ``pairwise_rerank``, so
the caller cannot tell a dead reranker from a reranker that changed nothing. That is why
the failure is recorded in ``channel_health`` rather than only logged.
"""
from __future__ import annotations

import asyncio
import base64

from app.core.logger import get_logger
from app.service.search import channel_health

log = get_logger(__name__)

# Chua doi tu mac dinh cua template (app/service/rerank/qwen3_vl_reranker.jinja). Doi no la
# doi thang cai model dang cham, nen phai la mot phep do rieng, khong phai mot tien the.
DEFAULT_INSTRUCTION = "Given a search query, retrieve relevant candidates that answer the query."


def _data_url(image: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii")


def rank_by_score(candidates: list, scores: list[float]) -> list:
    """Sap giam dan theo diem. Diem bang nhau thi GIU nguyen thu tu truy xuat.

    Thuan, de test rieng. ``sorted`` on dinh nen chi can khoa mot chieu — khong dua
    ``global_id`` vao khoa, vi lam vay la boc mot thu tu tuy tien de lam thu tu chinh
    thuc moi khi reranker khong phan biet noi hai khung.
    """
    if len(candidates) != len(scores):
        raise ValueError(f"lech so luong: {len(candidates)} ung vien vs {len(scores)} diem")
    return [c for _, c in sorted(
        zip(scores, candidates), key=lambda p: -p[0]
    )] if candidates else []


async def pointwise_rerank(
    base_url: str,
    model: str,
    blob_store,
    query: str,
    candidates: list,
    top_n: int = 30,
    timeout_s: float = 180.0,
    instruction: str = DEFAULT_INSTRUCTION,
    anh_max_px: int = 0,
) -> list:
    """Rerank the top-N candidates by cross-encoder relevance score.

    ``base_url`` is the vLLM pooling server's root (e.g. ``http://localhost:18002``);
    the score path is appended here so callers configure one URL, not two.
    """
    cands = list(candidates)[:top_n]
    if len(cands) < 2:
        return cands

    images = await asyncio.gather(*[
        asyncio.to_thread(blob_store.get_keyframe_bytes, c.video_id, c.frame_idx)
        for c in cands
    ], return_exceptions=True)

    # Mot khung khong lay duoc anh thi KHONG the cham, va bo qua no la am tham day no
    # xuong day. Giu lai dung thu hang truy xuat cua no thay vi bia mot diem.
    cham, giu = [], []
    for c, img in zip(cands, images):
        (giu if isinstance(img, BaseException) or not img else cham).append((c, img))
    if len(cham) < 2:
        log.warning("pointwise_no_images", n_candidates=len(cands), n_scorable=len(cham))
        return cands

    def _goi() -> list[float]:
        import requests

        from app.core.thu_nho_anh import thu_nho_jpeg

        # Thu nho anh (giai nen + resize) o day, TRONG luong chay trong to_thread — lam
        # viec nay ngoai _goi se chen event loop.
        body = {
            "model": model,
            "text_1": query,
            "text_2": [
                {"content": [{"type": "image_url",
                              "image_url": {"url": _data_url(thu_nho_jpeg(img, anh_max_px))}}]}
                for _, img in cham
            ],
            "instruction": instruction,
        }
        r = requests.post(f"{base_url.rstrip('/')}/score", json=body, timeout=timeout_s)
        r.raise_for_status()
        return [float(x["score"]) for x in r.json()["data"]]

    try:
        scores = await asyncio.to_thread(_goi)
    except Exception as exc:  # noqa: BLE001 — mot reranker chet khong duoc lam chet truy van
        log.warning("pointwise_score_failed", error=str(exc), n=len(cham))
        channel_health.record_error("vlm_rerank", exc)
        return cands
    if len(scores) != len(cham):
        exc = ValueError(f"server tra {len(scores)} diem cho {len(cham)} khung")
        log.warning("pointwise_score_count_mismatch", error=str(exc))
        channel_health.record_error("vlm_rerank", exc)
        return cands

    xep = rank_by_score([c for c, _ in cham], scores)
    # Cung ly do voi pairwise: "chay 30 luot cham" dung tren MOI luot, ke ca luot khong doi
    # gi. Dem so khung THUC SU nhay hang, de mot reranker im lang khong bao cao la khoe.
    goc = [c for c, _ in cham]
    channel_health.record_ok("vlm_rerank", sum(1 for a, b in zip(goc, xep) if a is not b))
    return xep + [c for c, _ in giu]
