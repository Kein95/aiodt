"""VQA over candidate keyframes — the vision chain answers each frame with a confidence.

Fetches each candidate's JPEG bytes from MinIO and asks the vision LLM the
question. Calls are bounded by a semaphore (provider rate-limit safety) and run
concurrently; a missing image or a failed call drops that candidate rather than
failing the batch.
"""
from __future__ import annotations

import asyncio
from typing import Iterable

from app.core.logger import get_logger
from app.service.search import channel_health
from app.service.vlm_concurrency import goi_vlm

log = get_logger(__name__)


async def answer_candidates(
    vision,
    blob_store,
    question: str,
    candidates: Iterable,
    max_concurrency: int = 5,
    text_repo=None,
    context_span: int = 600,
) -> dict[str, tuple[str, float, bool]]:
    """VQA each candidate. Returns ``global_id -> (answer, confidence, parsed)``.

    ``parsed`` (from 2026-08-15) is False on the JSON-fallback path, where confidence
    is the placeholder 0.5 rather than the model's own judgement.

    ``candidates`` are objects exposing ``global_id``, ``video_id``, ``frame_idx``.
    Candidates whose image is missing or whose VQA call errors are omitted.

    ``text_repo`` (optional) supplies the OCR/ASR/caption text around each frame, which is
    where most QA answers actually live: measured 2026-08-05, three of the five BTC QA queries
    have the gold answer in that text and none of them can be read off the frame image alone.
    Windows are cached per video and per ``context_span`` bucket, so a 50-candidate pool costs
    a handful of ES calls rather than fifty.
    """
    cand_list = list(candidates)
    if not cand_list:
        return {}
    sem = goi_vlm(max_concurrency)
    ctx_cache: dict[tuple[str, int], str] = {}
    ctx_lock = asyncio.Lock()
    had_error = False  # any candidate's VLM call raising flips this

    async def _context(cand) -> str:
        if text_repo is None:
            return ""
        key = (cand.video_id, int(cand.frame_idx) // max(context_span, 1))
        async with ctx_lock:
            if key in ctx_cache:
                return ctx_cache[key]
        try:
            text = await text_repo.channel_text_window(
                cand.video_id, int(cand.frame_idx), span=context_span
            )
        except Exception as exc:  # noqa: BLE001 — grounding is a bonus, never a blocker
            log.warning("qa_context_failed", video_id=cand.video_id, error=str(exc))
            text = ""
        async with ctx_lock:
            ctx_cache[key] = text
        return text

    async def _one(cand) -> tuple[str, tuple[str, float, bool] | None]:
        nonlocal had_error
        async with sem:
            try:
                img = await asyncio.to_thread(
                    blob_store.get_keyframe_bytes, cand.video_id, cand.frame_idx
                )
                if not img:
                    return cand.global_id, None
                res = await vision.vqa(img, question, await _context(cand))
                if not res.parsed:
                    log.warning("vqa_json_fallback", global_id=cand.global_id)
                return cand.global_id, (res.answer, res.confidence, res.parsed)
            except Exception as exc:  # noqa: BLE001 — drop one candidate, keep batch
                log.warning("vqa_failed", global_id=cand.global_id, error=str(exc))
                # Degrade stays "drop this candidate" (unchanged) — just record that the
                # VLM call itself failed, so a provider outage is visible in /health
                # instead of reading identically to "this frame had no answer".
                had_error = True
                channel_health.record_error("vqa", exc)
                return cand.global_id, None

    results = await asyncio.gather(*[_one(c) for c in cand_list])
    out = {gid: ac for gid, ac in results if ac is not None}
    # Only report healthy if EVERY candidate's VLM call actually ran clean — one
    # failure must keep the channel flagged broken, not get papered over by the
    # next candidate's success.
    if not had_error:
        channel_health.record_ok("vqa", len(out))
    return out
