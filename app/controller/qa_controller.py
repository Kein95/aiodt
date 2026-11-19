"""Q&A orchestration: KIS candidates → (optional rerank) → VQA → composite rank.

Reuses the KIS subroutine to get a candidate pool, optionally pairwise-reranks
it, asks the vision chain to answer the question on each keyframe, normalizes answers, and
ranks by ``α·retrieval + (1−α)·confidence``. If the vision client is unavailable
(no key), it degrades to retrieval-only rows with empty answers.
"""
from __future__ import annotations

from app.controller.kis_controller import kis_search_with_applied
from app.core.logger import get_logger
from app.core.retrieval_deps import RetrievalDeps
from app.factory.llm_factory import LlmFactory
from app.schema.qa import QaHit
from app.service.qa.answer_normalizer import normalize_answer
from app.service.qa.composite_ranker import rank_by_composite
from app.service.qa.qa_answerer import answer_candidates
from app.service.qa.verification import apply_verification
from app.service.rerank.pairwise import pairwise_rerank

log = get_logger(__name__)

_VQA_POOL = 50  # default candidates sent to the VLM (overridable via settings.qa_vqa_pool)


def _to_hit(cand, answer: str, confidence: float, parsed: bool | None = None) -> QaHit:
    return QaHit(
        global_id=cand.global_id,
        video_id=cand.video_id,
        frame_idx=cand.frame_idx,
        pts_time=cand.pts_time,
        answer=answer,
        confidence=confidence,
        retrieval_score=cand.score,
        score=0.0,
        parsed=parsed,
        keyframe_url=cand.keyframe_url,
    )


def _extend_with_retrieval_rows(ranked: list[QaHit], candidates: list, top_k: int) -> list[QaHit]:
    """Fill the unused row budget with deeper retrieval rows carrying the leading answer.

    The VLM is asked on a bounded pool (``qa_vqa_pool``), so answered rows run out long before
    the rows a query is allowed to submit — measured on the real competition set, every QA
    query shipped 50 of its 100 rows. A row scores only when video, frame and answer are all
    right together, and the answer belongs to the question rather than to any one frame, so
    the leading answer is carried onto the deeper candidates. They go strictly after every
    answered row: if the carried answer is wrong, such a row scores the same zero as the empty
    slot it replaces, and if it is right, a frame the VLM never saw can still land the moment.
    """
    if not ranked or len(ranked) >= top_k:
        return ranked
    lead = ranked[0].answer
    seen = {h.global_id for h in ranked}
    extra = [_to_hit(c, lead, 0.0) for c in candidates if c.global_id not in seen]
    return ranked + extra[: top_k - len(ranked)]


async def qa_answer(
    query: str,
    deps: RetrievalDeps,
    top_k: int = 100,
    use_rerank: bool = False,
    verify: bool = False,
    query_en: str | None = None,
    pham_vi: list[str] | None = None,
) -> tuple[list[QaHit], str]:
    """Trả về (hits, query_en) — EN thực dụng kênh dense lượt này để UI echo lại.

    ``query_en`` khác rỗng = người soi TỰ DỊCH (hộp bản dịch ở QaView): retrieval bỏ
    lượt LLM dịch và dùng đúng chuỗi này cho kênh dense — cùng hợp đồng với /kis/search.
    """
    settings = deps.settings
    # task_type="qa" → routed fusion emphasizes the text channel (answers live in ASR/OCR),
    # not the visual-heavy KIS prior. Without this, QA inherits "kis" and the routing inverts.
    vqa_pool = getattr(settings, "qa_vqa_pool", _VQA_POOL)
    # Retrieve the whole row budget but keep the VLM pool bounded: asking the VLM is what costs
    # time, retrieving deeper costs almost nothing, and the rows past the pool are still worth
    # submitting — see _extend_with_retrieval_rows.
    # Cost of the pool, measured 2026-08-05 rather than assumed: one ai-box VQA call takes 5.7s
    # (qwen3.6-flash) to 22s (qwen3.7-flash), not the ~0.5s this comment used to claim. At
    # concurrency 5 a 50-candidate pool is 10 sequential rounds, which is why a QA query takes
    # ~52s end to end. Raising the pool multiplies wall-clock; raising vlm_max_concurrency is
    # the lever that does not, up to whatever the gateway tolerates.
    candidates, applied = await kis_search_with_applied(
        query, deps, top_k=max(top_k, vqa_pool), use_object_filter=False, expand=False,
        task_type="qa",
        max_per_video=0,  # VQA needs all relevant frames per video — disable the KIS-UI per-video cap
        query_en=query_en,
        pham_vi=pham_vi,
    )
    if not candidates:
        return [], applied.query_en

    try:
        vision = LlmFactory(settings).vision()
    except Exception as exc:  # noqa: BLE001 — no vision key → retrieval-only fallback
        log.warning("qa: vision client unavailable", error=str(exc))
        return [_to_hit(c, "", 0.0) for c in candidates[:top_k]], applied.query_en

    if use_rerank:
        candidates = await pairwise_rerank(
            vision, deps.minio_repo, query, candidates,
            max_concurrency=settings.vlm_max_concurrency,
        )

    asked = candidates[:vqa_pool]
    answers = await answer_candidates(
        vision, deps.minio_repo, query, asked, settings.vlm_max_concurrency,
        # Ground the answer in the OCR/ASR/caption we already extracted for these frames.
        # The question usually asks about text on screen or words spoken, not about what the
        # picture looks like, so the frame image alone is the wrong evidence to hand over.
        text_repo=deps.es_repo,
        context_span=settings.qa_context_span_frames,
    )

    hits: list[QaHit] = []
    for cand in asked:
        answered = answers.get(cand.global_id)
        if answered is None:
            continue
        answer, confidence, parsed = answered
        hits.append(_to_hit(cand, normalize_answer(answer), confidence, parsed))

    if not hits:
        # Truy xuất ĐÃ ra khung, chỉ VLM là hỏng (hết hạn mức, ngắt mạch, mạng rớt). Trả về
        # hàng chỉ-truy-xuất y như nhánh "không có khoá thị giác" ở trên: người soi vẫn đọc
        # được đáp án bằng mắt trên ảnh. Trả [] là vứt luôn phần đã tìm ra và màn hình báo
        # "không tìm thấy khung nào" — đọc y hệt như truy xuất trượt, trong khi nó không trượt.
        log.warning("qa: khong khung nao co dap an, tra hang chi-truy-xuat",
                    n_candidates=len(candidates), n_asked=len(asked))
        return [_to_hit(c, "", 0.0) for c in candidates[:top_k]], applied.query_en
    ranked = rank_by_composite(hits, alpha=settings.qa_alpha)[:top_k]
    # Additive conformal answer_set (always); majority-vote overturn opt-in via
    # ``verify`` (default off → live default answer unchanged until Phase-1 GT).
    verified = apply_verification(
        ranked, verify,
        coverage=getattr(settings, "qa_conformal_coverage", 0.8),
        max_set=getattr(settings, "qa_conformal_max", 5),
        vote_min_agreement=getattr(settings, "qa_vote_min_agreement", 0.5),
    )
    return _extend_with_retrieval_rows(verified, candidates, top_k), applied.query_en


class _KhungGhim:
    """Candidate tối giản cho lượt trả lời THEO KHUNG GHIM.

    ``answer_candidates`` chỉ đọc ``global_id``/``video_id``/``frame_idx`` (và
    ``_to_hit`` thêm pts/score/url đều là trường trưng bày) nên một đối tượng này
    là đủ — không cần fake cả KeyframeHit của KIS.
    """

    def __init__(self, video_id: str, frame_idx: int) -> None:
        self.global_id = f"{video_id}_{frame_idx}"
        self.video_id = video_id
        self.frame_idx = frame_idx
        self.pts_time = None
        self.score = 0.0
        self.keyframe_url = None


async def qa_answer_frame(
    query: str,
    deps: RetrievalDeps,
    video_id: str,
    frame_idx: int,
) -> list[QaHit]:
    """Trả lời MỘT khung do người soi chọn — không retrieval lại.

    Người soi đã công nhận khung này là đúng (soi bằng ảnh to ở modal); lượt chạy
    đầy đủ quạt cả pool 50 khung và xếp hạng composite, còn lượt này chỉ hỏi VLM
    đúng khung được ghim kèm cửa sổ OCR/ASR quanh nó: ~1 lần gọi VLM thay vì
    ~52 s. Trả [] khi ảnh thiếu/VLM hỏng/không có khoá thị giác — frontend hiểu
    là "chạy lại không được" và mở đường Nhập trực tiếp.
    """
    settings = deps.settings
    try:
        # Lượt ghim là lúc người soi đang chờ trước màn hình: cho VLM mạnh nhất đứng đầu
        # (QA_STRONG_MODEL, vd plan:qwen3.8-max — 1 ảnh/lần bấm, giá không đáng kể),
        # chuỗi vision() thường ở phía sau làm lưới.
        vision = LlmFactory(settings).qa_strong_vision()
    except Exception as exc:  # noqa: BLE001 — no vision key → nothing to ask
        log.warning("qa-frame: vision client unavailable", error=str(exc))
        return []

    pinned = _KhungGhim(video_id, frame_idx)
    answers = await answer_candidates(
        vision, deps.minio_repo, query, [pinned], settings.vlm_max_concurrency,
        # Cùng nguồn grounding với lượt đầy đủ: phần lớn đáp án QA sống trong chữ
        # quanh khung (OCR/ASR) chứ không đọc được từ ảnh.
        text_repo=deps.es_repo,
        context_span=settings.qa_context_span_frames,
    )
    answered = answers.get(pinned.global_id)
    if answered is None:
        log.warning("qa-frame: VLM khong tra loi duoc khung ghim", video_id=video_id, frame_idx=frame_idx)
        return []
    answer, confidence, parsed = answered
    return [_to_hit(pinned, normalize_answer(answer), confidence, parsed)]
