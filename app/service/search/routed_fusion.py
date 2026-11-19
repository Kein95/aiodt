"""Query-routed fusion for the app — promotes the proven eval prototype.

Hypothesis (synthetic-GT, NOT yet validated on real-competition recall): flat equal-weight
RRF DILUTES the strongest channel; weighting each channel per query-type recovers it. The
task type is KNOWN at submission, so the per-task prior is FREE (no per-query LLM);
``classify_query`` is the optional per-query tail that degrades to flat weights on LLM failure.

``TASK_PRIORS`` are PROVISIONAL facet priors — the mean of an LLM facet-classifier run over
the BTC query texts (CLIP=visual, ASR=spoken, OCR=on-screen-text). They are NOT recall-measured:
no real frame-level GT exists yet. Treat them as a baseline to ABLATE against flat RRF once the
P0 eval gate lands (plans/260627-0807-seam-driven-debug-to-ab-paper), then re-fit or prune.

The app combines ASR+OCR+captions into ONE ``bm25`` lexical channel and has a ``dense_pe_core``
visual channel + an ``object`` channel — they do NOT 1:1 match the CLIP/ASR/OCR facets, so
``channel_weight`` maps the facets onto the real app sources (documented below).
"""
from __future__ import annotations

from app.service.search.fusion import weighted_rrf

# PROVISIONAL facet priors — LLM-classifier means over BTC query texts, NOT recall-validated
# (pending the P0 real-GT eval gate). Keys: CLIP=visual, ASR=spoken, OCR=text.
TASK_PRIORS: dict[str, dict[str, float]] = {
    "kis": {"CLIP": 0.91, "ASR": 0.12, "OCR": 0.19},
    "trake": {"CLIP": 0.93, "ASR": 0.06, "OCR": 0.01},
    "qa": {"CLIP": 0.59, "ASR": 0.33, "OCR": 0.60},
    "vkis": {"CLIP": 1.0, "ASR": 0.0, "OCR": 0.0},  # placeholder: VKIS has 0 queries in the set — unmeasured
}
_FLAT = {"CLIP": 1.0, "ASR": 1.0, "OCR": 1.0}


def facet_prior(task_type: str) -> dict[str, float]:
    """Measured facet weights for a task; unknown task → flat (≡ plain RRF)."""
    return TASK_PRIORS.get((task_type or "").lower(), _FLAT)


def _facet_to_channel(source: str, facets: dict[str, float]) -> float:
    """Map an app ranker ``source`` → weight from a facet dict ``{CLIP,ASR,OCR}``.

    - ``dense_pe_core`` / ``dense_pe_core_<i>`` (visual) ← CLIP facet.
    - ``bm25_asr`` ← ASR facet, ``bm25_ocr`` ← OCR facet (split channels, F2): each text
      facet weights its own channel 1:1, and a keyframe matched in both is RRF-reinforced.
    - ``bm25_caption`` ← max(ASR, OCR): captions are dense human text with no separate
      facet, so they inherit the higher text facet.
    - ``bm25`` (legacy merged channel: ASR+OCR+captions in one) ← max(ASR, OCR): the
      un-split channel inherits whichever text facet weighs higher.
    - ``dense_caption*`` ← max(ASR, OCR), NOT the CLIP facet: it searches the same caption text
      as ``bm25_caption`` and only differs in matching by meaning instead of by word, so it is
      text evidence. It is checked before the ``dense`` prefix, which otherwise claims it for
      the visual facet and would weight a text channel as though it had looked at the pixels.
      Prefix, not equality: ``dense_caption_en`` asks the same caption index with the EN
      translation and is the same kind of evidence, so it must not fall through to CLIP.
    - ``object`` (OIV4 entities — visual evidence) ← CLIP facet × 0.5 (supporting, not primary).
    - anything else → 1.0 (never silently zero an unknown channel).
    """
    if source.startswith("dense_caption"):
        # NOT halved, unlike `object` and `bm25_kw`. Halving was tried on the 28-query L bed
        # (2026-08-05, --use-en, deterministic arm) on the theory that a lighter channel could
        # add rows without displacing correct ones. It measured WORSE than switching the channel
        # off: 0.621 half / 0.636 off / 0.643 full. The per-query table says why — half weight
        # keeps the damage but loses the payoff. The gold this channel costs (rank 8 → outside
        # the top 100) is gone at BOTH weights, so it was never a displacement the weight could
        # prevent; while the biggest rescue (rank 81 → 3) only happens at full weight and
        # vanishes at half. Do not "soften" this channel again without re-measuring.
        return max(facets["ASR"], facets["OCR"])
    if source.startswith("dense"):
        return facets["CLIP"]
    if source == "bm25_asr" or source == "bm25_asr_facet":
        return facets["ASR"]
    if source == "bm25_ocr" or source == "bm25_ocr_facet":
        # `*_facet` = the same index asked with ONLY the phrases the query says are printed
        # on screen, instead of the whole sentence. Same evidence kind, so the same facet
        # weight — full, not halved like `bm25_kw`: those terms are QUOTED from the query,
        # not guessed from world knowledge, so the failure mode the halving guards against
        # (a plausible proper noun that exists in the wrong video) does not apply.
        return facets["OCR"]
    if source == "bm25_caption" or source == "bm25":
        return max(facets["ASR"], facets["OCR"])
    if source == "bm25_kw":
        # World-knowledge keyword ranker: searches the SAME OCR/ASR text, so it takes the same
        # text facet — but halved. Its terms are GUESSED rather than quoted from the query, and
        # a guessed proper noun that happens to exist in the corpus points at the wrong video
        # with high IDF. Half weight lets it add rows underneath without letting one bad guess
        # steer the head (which `protect_dense_head` also guards).
        return max(facets["ASR"], facets["OCR"]) * 0.5
    if source == "object":
        return facets["CLIP"] * 0.5
    return 1.0


def channel_weight(source: str, task_type: str) -> float:
    """Channel weight from the MEASURED per-task prior (free; task known at submission)."""
    return _facet_to_channel(source, facet_prior(task_type))


def task_route(ranker_lists, task_type, k: int = 60, top_k=None):
    """Fuse ranker lists weighted by the measured prior for ``task_type`` (zero LLM cost)."""
    return weighted_rrf(ranker_lists, lambda s: channel_weight(s, task_type), k=k, top_k=top_k)


async def classify_query(settings, query: str) -> dict[str, float]:
    """Optional per-query facet weights via the LLM (the ~2-5pp tail on top of task priors).

    Returns ``{"CLIP","ASR","OCR"}`` weights. Degrades to flat ``_FLAT`` on ANY failure
    (missing key, network, malformed reply) so routing never crashes a request.
    """
    import json

    from app.factory.llm_factory import LlmFactory

    prompt = (
        f'Câu truy vấn tìm video tiếng Việt: "{query}"\n'
        "Nội dung cần tìm nằm ở đâu? Cho điểm 0..1 mỗi loại:\n"
        "- visual: thứ NHÌN THẤY (vật, người, cảnh, màu, hành động)\n"
        "- spoken: thứ được NÓI/đọc (lời thoại, tên, số liệu)\n"
        "- text: CHỮ trên màn hình (biển, tiêu đề, phụ đề)\n"
        'Trả JSON: {"visual":<0..1>,"spoken":<0..1>,"text":<0..1>}.'
    )
    try:
        client = LlmFactory(settings).text_for_expansion()
        resp = await client._json_chat(prompt, 0.0)  # JSON-mode chat over the text chain
        data = json.loads(resp.choices[0].message.content or "{}")
        w = {
            "CLIP": float(data.get("visual", 0.0)),
            "ASR": float(data.get("spoken", 0.0)),
            "OCR": float(data.get("text", 0.0)),
        }
        return w if any(v > 0 for v in w.values()) else dict(_FLAT)
    except Exception:  # noqa: BLE001 — never crash routing on a classify failure
        return dict(_FLAT)
