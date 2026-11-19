"""Q-Gate: rule-based per-query facet modulation for routed fusion (NO LLM).

Why: the measured task-prior is visual-dominant (KIS CLIP=0.91, OCR=0.19, ASR=0.12).
A KIS query that EXPLICITLY asks about on-screen text ("biển hiệu ghi ...") or speech
("người dẫn nói ...") would have its answer channel drowned. Q-Gate reads cheap VN
keyword cues in the QUERY and LIFTS the matching facet (OCR or ASR) of that task's
prior — clamped to [0,1] so CLIP stays dominant. We only ever RAISE a low text/spoken
facet; CLIP is never modulated.

Inspired by Q-Gate (arXiv 2604.17422) query-modulated routing, but RULE-BASED to stay
inside the <1s latency budget. The LLM variant is ``routing_mode='per_query'``
(``routed_fusion.classify_query``); Q-Gate is the free middle ground, selected via
``routing_mode='gate'``. Pure, deterministic, ~microseconds.
"""
from __future__ import annotations

from app.service.search.routed_fusion import _facet_to_channel, facet_prior

# Cues for ON-SCREEN TEXT → lift the OCR facet. Curated to avoid ambiguous bare verbs.
_TEXT_CUES: tuple[str, ...] = (
    "chữ", "dòng chữ", "chữ trên", "biển hiệu", "biển báo", "bảng hiệu", "băng rôn",
    "khẩu hiệu", "biểu ngữ", "tiêu đề", "dòng tít", "phụ đề", "chú thích", "biển số",
    "logo", "nhãn hiệu", "ticker", "thanh chữ",
)
# Cues for SPOKEN / NARRATION → lift the ASR facet.
_SPOKEN_CUES: tuple[str, ...] = (
    "nói", "phát biểu", "tuyên bố", "phát ngôn", "phỏng vấn", "cho biết", "trả lời",
    "lời thoại", "tường thuật", "dẫn lời", "bình luận", "phát thanh", "phát ngôn",
)
_BOOST = 2.0  # multiplier on the cued facet (conservative; result clamped to 1.0)
_FACETS = ("CLIP", "ASR", "OCR")


def gate_multipliers(query: str) -> dict[str, float]:
    """Per-facet multiplier {CLIP,ASR,OCR} from rule-based VN cues. 1.0 = unchanged.

    CLIP is never modulated (visual stays the measured dominant); only OCR/ASR are lifted.
    """
    q = (query or "").lower()
    mult = {"CLIP": 1.0, "ASR": 1.0, "OCR": 1.0}
    if any(cue in q for cue in _TEXT_CUES):
        mult["OCR"] = _BOOST
    if any(cue in q for cue in _SPOKEN_CUES):
        mult["ASR"] = _BOOST
    return mult


def gate_facets(base_facets: dict[str, float], query: str) -> dict[str, float]:
    """Apply per-query multipliers to base task-prior facets; clamp each to [0,1]."""
    m = gate_multipliers(query)
    return {f: min(max(base_facets.get(f, 0.0) * m[f], 0.0), 1.0) for f in _FACETS}


def gated_channel_weight(source: str, task_type: str, query: str) -> float:
    """Channel weight from the per-query-gated facet (free, no LLM).

    Drop-in replacement for ``routed_fusion.channel_weight`` when ``routing_mode='gate'``.
    """
    return _facet_to_channel(source, gate_facets(facet_prior(task_type), query))
