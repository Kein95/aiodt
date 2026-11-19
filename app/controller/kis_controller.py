"""KIS (textual keyframe) retrieval orchestration.

Pipeline: query expansion → dense (visual) + BM25 + object filter → RRF fuse →
pts_time resolve → time_range trim → MMR diversify → KeyframeHit list.

Every channel degrades to an empty list on store/model failure so a missing
component never fails the whole search — the surviving channels still fuse.

Public API
----------
- ``kis_search(...)``             → list[KeyframeHit]   (backward-compatible; wrapper)
- ``kis_search_with_applied(...)``→ tuple[list[KeyframeHit], AppliedDecomposition]

Module-level helpers (exported for unit tests)
----------------------------------------------
- ``_boost(weight_fn, text_boost)``         → callable
- ``_apply_time_range_filter(fused, rng)``  → list[FusedHit]
- ``_fill_row_budget(capped, pool, top_k)`` → list[FusedHit]
"""
from __future__ import annotations

import asyncio

from app.core.logger import get_logger
from app.core.retrieval_deps import RetrievalDeps
from app.schema.agent import FusedHit, RankerHit
from app.schema.search_response import AppliedDecomposition, KeyframeHit
from app.service.expansion.object_extractor import extract_objects
from app.service.expansion.query_expander import (
    expand_keywords_vn,
    expand_query,
    expand_query_english,
)
from app.service.expansion.query_facets import extract_query_facets, lexical_text
from app.service.search import channel_health
from app.service.search.bm25_search import bm25_search, split_bm25_by_channel
from app.service.search.dense_search import dense_search
from app.service.search.diversify import cap_per_video, mmr
from app.service.search.fusion import rrf, weighted_rrf
from app.service.search.object_filter import object_filter
from app.service.search.routed_fusion import (
    _facet_to_channel,
    channel_weight,
    classify_query,
    task_route,
)

log = get_logger(__name__)

_CANDIDATE_TOP = 300  # per-ranker candidate depth before fusion
_FUSE_TOP = 200       # RRF output handed to diversify (and later to VLM rerank)
_OBJECT_AND_MIN = 5   # AND object filter below this → retry as OR
_MAX_QUERY_VARIANTS = 8  # hard cap on multi-query fan-out
# Videos whose speech may vote on the fused order. Deliberately tiny: a long transcript matches a
# few query words in almost any video, so a wide prior votes for everything and discriminates
# nothing — measured 26/07, letting 50 videos vote scored below letting 3 vote at every alpha.
_ASR_PRIOR_TOP_VIDEOS = 3


# ---------------------------------------------------------------------------
# Pure module-level helpers (unit-testable, no deps)
# ---------------------------------------------------------------------------

def _boost(weight_fn, text_boost):
    """Wrap weight_fn to scale EVERY bm25* text channel by text_boost.

    A hit's source is tagged ``bm25`` when the text channels are merged, or
    ``bm25_asr`` / ``bm25_ocr`` / ``bm25_caption`` when ``bm25_channel_split``
    is on (the default). The knob must therefore match the ``bm25`` *prefix*,
    not the exact string ``"bm25"`` — matching only ``"bm25"`` makes text_boost
    a silent no-op under the default split config (F2 de-inert fix).

    text_boost=None → returns weight_fn unchanged (identity, no allocation).
    text_boost=N    → new callable where every bm25* source weight = fn(s) * N
                       and all non-text sources (dense/object/…) pass through.
    """
    if text_boost is None:
        return weight_fn
    return lambda s: weight_fn(s) * text_boost if s.startswith("bm25") else weight_fn(s)


def _restore_dense_head(hits: list[FusedHit], dense_head: FusedHit | None) -> list[FusedHit]:
    """Put the dense channel's own top frame back at rank 1, keeping every other row's order.

    The text channels are allowed to add rows anywhere below, but not to take rank 1 away from
    the visual channel. Measured 2026-07-26 over 61 BTC KIS queries, 3 pinned translations: BM25
    fusion alone is worth +0.0120, and the same fusion with rank 1 held is worth +0.0350 — it
    was displacing four golds out of the head, one of them from R-Score 1.0 to 0.0, and no
    position further down the list can pay that back. One query loses 1.0 -> 0.8 in exchange.

    Reinstates rather than merely holds: MMR or the per-video cap may have dropped the frame,
    and both reject for redundancy, which says nothing about whether it belongs at rank 1.
    """
    if dense_head is None or not hits:
        return hits
    tag = (dense_head.video_id, dense_head.frame_idx)
    at = next((i for i, h in enumerate(hits) if (h.video_id, h.frame_idx) == tag), None)
    if at == 0:
        return hits
    if at is None:  # dropped downstream — reinstate at rank 1, keeping the row budget
        return ([dense_head] + hits)[: len(hits)]
    return [hits[at]] + hits[:at] + hits[at + 1:]


def _yield_lone_head(hits: list[FusedHit], top_n: int) -> list[FusedHit]:
    """A rank 1 that only ONE channel voted for yields to the first nearby frame two agree on.

    Rank 1 is a fifth of the submission score, so it should go to the frame with the most
    independent evidence, not merely the highest fused number. A head seen by a single channel
    is one ranker's opinion; a frame that the visual channel AND a text channel both surfaced
    has been confirmed by evidence of a different kind. Row count is unchanged â€” the old head
    moves to rank 2, where it is still worth 0.8 if it was right.

    In practice this is a NARROWING of ``_restore_dense_head``, not a search of the top of the
    list. Counted over the 48 fires on a 211-query bed (since deleted): 43 take the row at rank
    the 48 challengers scored HIGHER than the head â€” i.e. the head is usually sitting at rank 1
    because that guard reinstated it over a better-scoring row. Holding rank 1 for the visual
    channel is right when the row it displaced is one channel's lone opinion, and wrong when
    that row is the one carrying two kinds of evidence. So ``top_n`` rarely binds; it is a
    bound on how far a promotion may reach, not the mechanism.

    Measured 2026-08-19, two beds, rerank off, ``protect_dense_head`` ON (so these are the gain
    ON TOP of that guard):
      bed 211  KIS  R@1 74 -> 78, BTC 0.7090 -> 0.7128 (fires 45: 7 gained, 3 lost)
      BTC gold  22  R@1  7 ->  8, BTC 0.7545 -> 0.7636 (fires  4: 1 gained, 0 lost)
    Same sign on both, and 11-vs-3 over the pooled decisive queries is past coin-flip. Widening
    to top-50 starts losing (+3): far enough down the list, "two channels agree" is two channels
    being wrong together.

    No extra guard from the score gap: over the 10 decisive queries the harmful and the helpful
    fires have the same spread (median -0.20 vs -0.19 relative), so there is nothing to threshold.
    """
    if top_n <= 0 or not hits or len(hits[0].source_ranks) > 1:
        return hits
    at = next((i for i, h in enumerate(hits[:top_n]) if i > 0 and len(h.source_ranks) >= 2), None)
    if at is None:
        return hits
    return [hits[at]] + hits[:at] + hits[at + 1:]


def _fill_row_budget(
    capped: list[FusedHit],
    pool: list[FusedHit],
    top_k: int,
) -> list[FusedHit]:
    """Top a short capped list back up to ``top_k`` with the frames the cap dropped.

    Filling 100 rows at 3 frames per video needs 34 distinct videos in the fused pool, and
    queries whose pool concentrates in a few videos — news studio framings especially —
    return far fewer: measured on the real competition set, one query filled 17 of its 100
    rows. Scoring keeps only the best row per query, so the dropped frames go strictly after
    the capped ones. They cannot displace a better row, and a list that stops early forfeits
    its deep-rank credit for nothing.
    """
    if len(capped) >= top_k:
        return capped
    kept = {h.global_id for h in capped}
    return capped + [h for h in pool if h.global_id not in kept]


def _apply_time_range_filter(
    fused: list[FusedHit],
    time_range: tuple[float, float] | None,
) -> list[FusedHit]:
    """Drop hits outside [start, end] seconds; hits with pts_time=None are dropped.

    time_range=None → passthrough (no filtering).
    """
    if time_range is None:
        return fused
    start, end = time_range
    return [h for h in fused if h.pts_time is not None and start <= h.pts_time <= end]


def _effective_en_bridge(multi_query_n: int, fast_path_setting: bool, override: bool | None) -> bool:
    """Whether the VN->EN LLM bridge fires for the KIS dense channel (base translate + widen).

    ``override`` is the per-request ``en_bridge`` field: None keeps the existing default
    (translate when widening is requested, or when the fast-path setting is on), True/False
    force it on/off regardless — False is the deliberate "floor" arm (see kis_search_with_applied).
    """
    if override is not None:
        return override
    return multi_query_n >= 2 or fast_path_setting


def _should_ask_caption_en(enabled: bool, en_probe: str, query: str) -> bool:
    """Ask captions_dense a second time in English only when there IS an English question.

    ``en_probe`` is the dense channel's first query, which is the EN translation when the
    bridge ran and the raw VN query when it did not (bridge off, or it degraded). Asking the
    same index the same text twice does not add evidence — it doubles one channel's vote in
    the fusion, which is a silent weight change disguised as a new channel.
    """
    probe = (en_probe or "").strip()
    return bool(enabled and probe and probe != (query or "").strip())


def _should_widen(multi_query_n: int, base_top1: float, gate: float) -> bool:
    """Adaptive multi-query gate (ICMR'26 00_adaptive-T2V; our measured n=4<n=1).

    Widen the dense channel to N RAG-fusion variants ONLY when expansion was asked
    for (n>=2) AND the base translated query retrieved weakly (top-1 cosine < gate).
    ``gate <= 0`` disables the gate → always widen when n>=2 (legacy behaviour).
    """
    if multi_query_n < 2:
        return False
    if gate <= 0:
        return True
    return base_top1 < gate


# ---------------------------------------------------------------------------
# Core implementation
# ---------------------------------------------------------------------------


async def _dense_search_queries(deps, settings, queries, ranker_lists, source_fn) -> float:
    """Encode ``queries`` in one locked forward, dense-search each, append surviving
    rankers to ``ranker_lists``, and return the best top-1 cosine seen (0.0 if none).

    Isolated so the dense channel can run the base query, inspect its confidence, and
    conditionally widen — without duplicating the encode/search/degrade plumbing.
    """
    try:
        vecs = await asyncio.to_thread(deps.visual_encoder.encode_texts, queries)
    except Exception as exc:  # noqa: BLE001 — encoder/model may be absent locally
        log.warning("kis dense encode skipped", error=str(exc))
        return 0.0
    best = 0.0
    for i, vec_visual in enumerate(vecs):
        try:
            dense_v = await dense_search(
                deps.milvus_repo,
                settings.milvus_collection_pe_core,
                vec_visual,
                top_k=_CANDIDATE_TOP,
                source=source_fn(i),
            )
            if dense_v:
                ranker_lists.append(dense_v)
                best = max(best, dense_v[0].score)
        except Exception as exc:  # noqa: BLE001 — store may be down locally
            log.warning("kis dense channel skipped", variant=i, error=str(exc))
    return best


def _object_channel_usable() -> bool:
    """Kenh `objects` co that su dung duoc khong.

    Kenh nam TRONG profile ship thi `/ready` da gac giup (server khong nhan luu luong khi
    no chet), nen khong kiem lai o day. Kenh KHONG nam trong profile thi khong ai gac —
    va mot request bat no len se AND voi index rong, cat sach ket qua, trong khi cong
    readiness van xanh. Do la duong duy nhat con lai de mot kenh chet lam hong mot cau.
    """
    from app.core import g0_gate, ship_profile  # lazy: tranh vong import

    if ship_profile.channel_on_serving_path("objects"):
        return True
    g0 = g0_gate.snapshot()
    if not g0 or not g0.get("es_reachable"):
        return False  # chua biet != san sang (cung luat voi /ready)
    return bool(((g0.get("channels") or {}).get("objects") or {}).get("docs"))


async def _kis_search_core(
    query: str,
    deps: RetrievalDeps,
    top_k: int = 100,
    use_object_filter: bool = True,
    expand: bool = True,
    task_type: str = "kis",
    objects: list[str] | None = None,
    time_range: tuple[float, float] | None = None,
    text_boost: float | None = None,
    dense_queries: list[str] | None = None,
    multi_query_n: int | None = None,
    kis_rerank: bool | None = None,
    kis_rerank_top_n: int | None = None,
    max_per_video: int | None = None,
    expand_confidence_gate: float | None = None,
    en_bridge: bool | None = None,
    caption_dense_en: bool | None = None,
    facets: dict[str, float] | None = None,
    query_en: str | None = None,
    pham_vi: list[str] | None = None,
) -> tuple[list[KeyframeHit], AppliedDecomposition]:
    """Full KIS pipeline returning hits + applied decomposition metadata.

    All channels degrade to [] on failure; the surviving channels still fuse.
    Early-return ``([], AppliedDecomposition())`` when all channels empty.

    ``multi_query_n`` / ``kis_rerank`` / ``max_per_video`` are PER-REQUEST overrides
    (None → fall back to the global Settings). The interactive UI sends
    multi_query_n=1 (fast, NO LLM — raw query, no EN expansion) and only the opt-in
    "reasoning" path sends >=2 and/or kis_rerank=True. The per-video cap is meant for
    the interactive UI only — QA/TRAKE/submission callers pass max_per_video=0 to
    DISABLE it (TRAKE's DP and QA's VQA need many same-video frames per video).

    ``query_en`` khác rỗng (sau strip) = client TỰ DỊCH: bỏ MỌI lượt LLM dịch
    (base translate, widen, facet) và dùng đúng chuỗi này cho kênh dense; các kênh
    từ vựng (BM25/vi_analyzer) vẫn giữ câu `query` gốc.
    """
    settings = deps.settings
    eff_multi_query_n = settings.multi_query_n if multi_query_n is None else multi_query_n
    eff_kis_rerank = settings.kis_rerank if kis_rerank is None else kis_rerank
    eff_max_per_video = settings.kis_max_per_video if max_per_video is None else max_per_video
    eff_gate = (
        settings.kis_expand_confidence_gate if expand_confidence_gate is None else expand_confidence_gate
    )
    # EN thực dụng của lượt này, echo về response (applied.query_en): override của client
    # > bản dịch/facet của engine > rỗng khi dịch bị bỏ (fast path tắt) hoặc hỏng
    # (bridge degrade về nguyên câu — câu Việt không phải "EN đang dùng").
    en_da_dung = (query_en or "").strip()
    variants = [query]
    if expand:
        variants = await expand_query(settings, query)
    bm25_text = " ".join(dict.fromkeys(variants))  # dedupe, keep order

    ranker_lists: list[list[RankerHit]] = []

    # --- Dense visual channel: PE-Core text embedding → keyframes_pe_core ------
    # Adaptive multi-query (ICMR'26 00_adaptive-T2V; our measured n=4<n=1): translate
    # the query to ONE EN phrase and search THAT first; widen to N RAG-fusion variants
    # only when the base retrieves weakly (top-1 cosine < gate) — greedy expansion over-
    # constrains queries the base already answers. Pre-supplied dense_queries (TRAKE
    # decompose) bypass expansion. n<2 keeps the fast path (translate-only or raw VN).
    # `en_bridge=False` is a deliberate floor arm (measure KIS with the LLM bridge
    # unreachable): it must win over BOTH the base translate and the widen step below,
    # not just the n<2 fast-path branch — an emptied text_chain raises instead of
    # degrading, so this is the only way to get a reproducible "no bridge" number.
    eff_en_bridge = _effective_en_bridge(eff_multi_query_n, settings.kis_translate_fast_path, en_bridge)
    pre_supplied = bool(dense_queries)
    en_ghi_de = en_da_dung  # override của client (đã strip); rỗng = không override
    # Facet routing REPLACES the translate call rather than adding one — the same round trip
    # returns the visual phrase AND the lexical payloads, so it costs no extra latency. None
    # (flag off, or any failure) → the untouched path below. See query_facets for the 87%
    # measurement that motivates it. Client đã tự dịch (`query_en`) thì cả lượt này cũng bỏ.
    facets = None
    if not pre_supplied and not en_ghi_de and eff_en_bridge and settings.query_facet_channels:
        facets = await extract_query_facets(settings, query)
    if not dense_queries:
        if en_ghi_de:
            # Client tự dịch: kênh dense chạy ĐÚNG chuỗi này, không chạm LLM dịch.
            dense_queries = [en_ghi_de]
        else:
            dense_queries = [query]
            if facets is not None:
                dense_queries = [facets.visual_en]
                en_da_dung = (facets.visual_en or "").strip()
            elif eff_en_bridge:
                # ONE LLM call: strict VN→EN translate + VN-name→appearance + de-negation
                # rewrite (see expand_query_english). Degrades to raw [query] on failure.
                dense_queries = await expand_query_english(settings, query, 1)
                ban_dich = (dense_queries[0] or "").strip() if dense_queries else ""
                en_da_dung = ban_dich if ban_dich and ban_dich != query.strip() else ""
    multi = len(dense_queries) > 1
    base_top1 = await _dense_search_queries(
        deps,
        settings,
        dense_queries,
        ranker_lists,
        (lambda i: f"dense_pe_core_{i}") if multi else (lambda _i: "dense_pe_core"),
    )
    # The dense channel's own best frame, noted before any text channel can reorder it. The
    # submission score reads max R-Score over top-{1,5,20,50,100}, so rank 1 carries a fifth of
    # the whole score and a hit displaced out of it is not recoverable further down the list.
    dense_best = (ranker_lists[0][0].video_id, ranker_lists[0][0].frame_idx) if ranker_lists else None

    # Adaptive widen: only when forced (n>=2) AND the base is weak. Client tự dịch
    # (`query_en`) thì bỏ luôn nhánh widen — nó là một lượt gọi LLM dịch nữa.
    if not pre_supplied and not en_ghi_de and eff_en_bridge and _should_widen(eff_multi_query_n, base_top1, eff_gate):
        n_variants = min(eff_multi_query_n, _MAX_QUERY_VARIANTS)
        if n_variants < eff_multi_query_n:
            log.warning(
                "multi_query_n clamped",
                requested=eff_multi_query_n,
                used=n_variants,
                cap=_MAX_QUERY_VARIANTS,
            )
        widen_qs = await expand_query_english(settings, query, n_variants)
        extra = [q for q in widen_qs if q not in dense_queries]
        if extra:
            await _dense_search_queries(
                deps, settings, extra, ranker_lists, lambda i: f"dense_pe_core_x{i}"
            )

    # --- BM25 lexical channel: transcripts / ocr / captions -------------------
    # F2: optionally split the merged channel into independent asr/ocr/caption ranker
    # lists so the per-task facet prior weights each text facet 1:1 and a keyframe
    # matched in multiple channels gets RRF-reinforced (flag-gated for ablation).
    bm25_hits, bm25_snippets = await bm25_search(
        deps.es_repo, bm25_text, settings, top_k=_CANDIDATE_TOP
    )
    # bm25_search() always records its own health under the hardcoded channel name
    # "bm25" (see app/service/search/bm25_search.py). The keyword-expansion call
    # further down reuses the same wrapper for a DIFFERENT query and would silently
    # overwrite this entry under the same key — snapshot it now so it can be
    # restored after that call (see channel_health.transfer below).
    _main_bm25_health = channel_health.snapshot().get("bm25")
    # --- Caption dense-text channel: same caption text, matched by meaning ----
    # A separate ranker from BM25 on purpose: a keyframe whose caption matches both by word and
    # by meaning then appears in two lists and gets RRF-reinforced, which is the whole point of
    # keeping the channels split (see split_bm25_by_channel).
    if settings.caption_dense_channel:
        try:
            qvec = await asyncio.to_thread(deps.vn_text_encoder.encode, bm25_text)
            cap_hits = await deps.es_repo.knn_search(
                qvec, settings.es_index_captions_dense, top_k=_CANDIDATE_TOP,
                source="dense_caption",
            )
            if cap_hits:
                ranker_lists.append(cap_hits)
            # This calls es_repo.knn_search() directly rather than through the
            # dense_search() wrapper (that wrapper targets Milvus's DenseSearcher,
            # a different repo/signature) — record health here so a broken caption
            # index is visible in /health instead of silently vanishing from it.
            channel_health.record_ok("dense_caption", len(cap_hits))
        except Exception as exc:  # noqa: BLE001 — a missing model/index must not fail a search
            log.warning("kis caption dense channel skipped", error=str(exc))
            channel_health.record_error("dense_caption", exc)

    # --- Caption text asked in ENGLISH ------------------------------------------------------
    # The EN translation above is bought for the visual channel and then thrown away by every
    # text channel, though measurement says it carries most of the signal: turning the bridge
    # off drops KIS 0.5308 -> 0.1412 (211-query bed, 2026-08-10).
    # Its own ranker (never merged into dense_caption) so a keyframe that answers in BOTH
    # languages is RRF-reinforced, and so the arm can be switched off by weight alone.
    # Skipped when the bridge produced nothing new — with no translation `dense_queries[0]` is
    # the raw VN query, and asking the same index the same thing twice only doubles its vote.
    eff_caption_dense_en = (caption_dense_en if caption_dense_en is not None
                            else settings.caption_dense_en_channel)
    en_probe = dense_queries[0] if dense_queries else ""
    if _should_ask_caption_en(eff_caption_dense_en, en_probe, query):
        # WHICH index is the only difference between the two plans, so both share this path:
        #   es_index_captions_dense_en = ""    -> plan A: ask the VN caption index
        #                                        cross-lingually (bge-m3 is multilingual)
        #   es_index_captions_dense_en = "..." -> plan B: ask the EN-translated index, EN-EN
        en_index = settings.es_index_captions_dense_en or settings.es_index_captions_dense
        try:
            qvec_en = await asyncio.to_thread(deps.vn_text_encoder.encode, en_probe.strip())
            cap_en_hits = await deps.es_repo.knn_search(
                qvec_en, en_index, top_k=_CANDIDATE_TOP,
                source="dense_caption_en",
            )
            if cap_en_hits:
                ranker_lists.append(cap_en_hits)
            channel_health.record_ok("dense_caption_en", len(cap_en_hits))
        except Exception as exc:  # noqa: BLE001 — same degrade rule as the VN twin above
            log.warning("kis caption dense EN channel skipped", error=str(exc))
            channel_health.record_error("dense_caption_en", exc)

    if bm25_hits:
        if settings.bm25_channel_split:
            ranker_lists.extend(split_bm25_by_channel(bm25_hits, settings))
        else:
            ranker_lists.append(bm25_hits)

    # --- Facet-routed lexical channels: ask ONE index with only ITS phrases ---------------
    # The main BM25 call above asked all three indices with the whole Vietnamese sentence.
    # Measured 2026-08-17 on 244 real queries: of the 11.7 words a query shares with its gold
    # frame's text, 10.2 are corpus-wide filler ("bên/trái/đường/xanh/áo") and only 1.5 locate
    # anything. These rankers carry the 1.5 alone. ADDITIVE, not a replacement: 32% of queries
    # yield no phrases at all, and for those the full-text channel is the only lexical evidence
    # there is — so this can add rows, never remove them.
    if facets is not None:
        for cum, index, source in (
            (facets.onscreen_text, settings.es_index_ocr, "bm25_ocr_facet"),
            (facets.spoken, settings.es_index_asr, "bm25_asr_facet"),
        ):
            text = lexical_text(cum)
            if not text:
                continue
            hits, _ = await bm25_search(
                deps.es_repo, text, settings, top_k=_CANDIDATE_TOP,
                indices=[index], source=source,
            )
            if hits:
                ranker_lists.append(hits)

    # --- World-knowledge keyword channel: name what the query only describes -------------
    # The dense channel gets the query translated INTO English; this goes the other way and
    # asks for the Vietnamese/on-screen strings the clip itself would carry. Measured
    # 2026-07-30: on 49 of 75 BTC queries the gold frame shares ZERO tokens with the query, so
    # the lexical channel cannot reach them by any ranking of the query's own words.
    #
    # Its own ranker list, never merged into `bm25_text`: one guessed proper noun that exists
    # in the corpus but belongs to another video would carry high IDF and dominate the whole
    # merged channel. Separate + half-weighted (see `_facet_to_channel`), it can only add rows
    # below, and `protect_dense_head` still owns rank 1.
    if settings.kw_expansion_channel:
        keywords = await expand_keywords_vn(settings, query)
        if keywords:
            kw_hits, _ = await bm25_search(
                deps.es_repo, " ".join(keywords), settings, top_k=_CANDIDATE_TOP
            )
            if kw_hits:
                ranker_lists.append(
                    [h.model_copy(update={"source": "bm25_kw"}) for h in kw_hits]
                )
            # The call above just overwrote channel_health["bm25"] with ITS OWN
            # result (bm25_search() hardcodes that channel name — see comment at
            # the main call above). Move what it wrote to "bm25_kw" and put the
            # main text channel's entry back, so the keyword channel no longer
            # erases the main one from /health.
            channel_health.transfer("bm25", "bm25_kw", restore=_main_bm25_health)

    # --- Object filter channel: OIV4 entities AND (fallback OR) ----------------
    entities_used: list[str] = []
    if use_object_filter and not _object_channel_usable():
        # Kenh `objects` KHONG nam trong profile ship, nen /ready khong gac no — mot
        # request bat len co the AND voi mot index rong va cat sach ket qua, ma cong
        # readiness van xanh. Ha xuong thay vi tu choi: cau van duoc tra loi bang cac
        # kenh con song, va ly do nam trong log + channel_health.
        log.warning("kis: bo qua object filter — kenh objects chua san sang")
        channel_health.record_error(
            "objects", RuntimeError("khong nam trong profile ship va chua co doc"))
        use_object_filter = False
    if use_object_filter:
        if objects is not None:
            # Caller-supplied override (UI object chips): skip LLM extract
            entities_used = list(objects)
        else:
            entities_used = await extract_objects(settings, query)
        if entities_used:
            obj_hits = await object_filter(
                deps.es_repo, entities_used, require_all=True, top_k=_CANDIDATE_TOP
            )
            if len(obj_hits) < _OBJECT_AND_MIN:
                obj_hits = await object_filter(
                    deps.es_repo, entities_used, require_all=False, top_k=_CANDIDATE_TOP
                )
            if obj_hits:
                ranker_lists.append(obj_hits)

    if not ranker_lists:
        log.warning("kis: all retrieval channels empty", query=query)
        return [], AppliedDecomposition()

    # --- Query-routed fusion ---------------------------------------------------
    # routing_mode picks strategy; any failure degrades to flat (never crashes).
    if facets:
        # Caller-supplied facet weights outrank every routing_mode: it is the only way to
        # ablate TASK_PRIORS itself, whose own header calls those numbers provisional and
        # not recall-measured. Same _facet_to_channel mapping as the branches below, so an
        # unseen source keeps its facet weight instead of falling back to 1.0.
        fixed = {k: float(facets.get(k, 0.0)) for k in ("CLIP", "ASR", "OCR")}
        fused = weighted_rrf(
            ranker_lists,
            _boost(lambda s: _facet_to_channel(s, fixed), text_boost),
            k=settings.rrf_k,
            top_k=_FUSE_TOP,
        )
    elif settings.routing_mode == "flat":
        if text_boost is None:
            fused = rrf(ranker_lists, k=settings.rrf_k, top_k=_FUSE_TOP)
        else:
            fused = weighted_rrf(
                ranker_lists,
                _boost(lambda _s: 1.0, text_boost),
                k=settings.rrf_k,
                top_k=_FUSE_TOP,
            )
    elif settings.routing_mode == "per_query":
        facet = await classify_query(settings, query)
        # Weight each source directly via _facet_to_channel (like the gate / task_prior
        # branches) rather than pre-building a dict over observed sources: a source not
        # seen at build time would otherwise fall back to 1.0 instead of its facet weight.
        fused = weighted_rrf(
            ranker_lists,
            _boost(lambda s: _facet_to_channel(s, facet), text_boost),
            k=settings.rrf_k,
            top_k=_FUSE_TOP,
        )
    elif settings.routing_mode == "gate":  # Q-Gate: per-query rule-based facets (no LLM)
        from app.service.search.query_gate import gated_channel_weight

        fused = weighted_rrf(
            ranker_lists,
            _boost(lambda s: gated_channel_weight(s, task_type, query), text_boost),
            k=settings.rrf_k,
            top_k=_FUSE_TOP,
        )
    else:  # "task_prior" (default) — free, task type known at submission
        fused = weighted_rrf(
            ranker_lists,
            _boost(lambda s: channel_weight(s, task_type), text_boost),
            k=settings.rrf_k,
            top_k=_FUSE_TOP,
        )

    # Video-level ASR prior: promote frames from videos whose speech matches the query. Speech
    # for the whole corpus has no timestamps, so it can only vote on the video, not the frame.
    if settings.asr_video_prior_alpha > 0 and fused:
        from app.service.search.asr_video_prior import apply_video_prior

        # Direct es_repo.bm25_search() call (not the bm25_search() service wrapper,
        # which hardcodes channel "bm25") — record health here ourselves so this
        # prior isn't invisible to /health, and so a store error here degrades
        # (no prior applied) instead of crashing the request, same as every other
        # channel in this pipeline.
        try:
            prior_hits = await deps.es_repo.bm25_search(
                bm25_text, [settings.es_index_asr_video], top_k=_ASR_PRIOR_TOP_VIDEOS,
                source="asr_video",
            )
            channel_health.record_ok("asr_video_prior", len(prior_hits))
        except Exception as exc:  # noqa: BLE001 — a bonus prior must not fail the whole search
            log.warning("kis asr video prior skipped", error=str(exc))
            channel_health.record_error("asr_video_prior", exc)
            prior_hits = []
        if prior_hits:
            fused = apply_video_prior(
                fused, {h.video_id: h.score for h in prior_hits},
                settings.asr_video_prior_alpha,
            )

    # Soft down-weight cross-video boilerplate (logos/slates/heavily-repeated framing)
    # by corpus spread. beta=0 → no-op (reversible). Applied before rerank/MMR so
    # demoted frames fall out of the top window naturally.
    if settings.boilerplate_downweight_beta > 0 and fused:
        from app.service.search.boilerplate_filter import downweight_boilerplate

        fused = downweight_boilerplate(
            fused, settings.boilerplate_downweight_beta, settings.boilerplate_spread_map_path
        )

    # Chip phạm vi chủ đề (UI /copilot + /kis): CỘNG điểm nhóm được chọn, không trừ
    # nhóm nào — GT ~20–30% câu cùng chủ đề nằm nhóm lân cận, cấm loại cứng. Cắm
    # trước rerank/MMR để hit được thưởng leo hạng trên cả hai đường xếp lại.
    if pham_vi and fused:
        from app.service.search.pham_vi import boost_pham_vi

        fused = boost_pham_vi(fused, pham_vi)

    # Cascade rerank (off by default — pairwise is ~1 VLM call/candidate).
    if eff_kis_rerank and len(fused) > 1:
        from app.factory.llm_factory import LlmFactory
        from app.service.rerank.pairwise import pairwise_rerank

        n = settings.kis_rerank_top_n if kis_rerank_top_n is None else kis_rerank_top_n
        try:
            if settings.rerank_score_base_url:
                # Cross-encoder cham diem: mot request cho ca top-N, khong neo, khong bo
                # phieu hai chieu. Tra ve HOAN VI y het pairwise_rerank, nen doan gan diem
                # lai ben duoi dung chung cho ca hai duong.
                from app.service.rerank.pointwise import pointwise_rerank

                head = await pointwise_rerank(
                    settings.rerank_score_base_url,
                    settings.rerank_score_model,
                    deps.minio_repo,
                    query,
                    fused[:n],
                    top_n=n,
                    anh_max_px=settings.vlm_image_max_px,
                )
            else:
                vision = LlmFactory(settings).vision()
                head = await pairwise_rerank(
                    vision,
                    deps.minio_repo,
                    query,
                    fused[:n],
                    max_concurrency=settings.vlm_max_concurrency,
                    top_n=n,
                )
            # pairwise_rerank returns a PERMUTATION; mmr() rebuilds the ranking from
            # rrf_score and ignores the order it is handed (its own contract says
            # "any order; relevance comes from rrf_score"). So a permutation alone was
            # discarded three lines later, and had been since the reranker was written:
            # measured 2026-08-10 on 211 queries, 25 of 29 challengers won their battle
            # and not one query's ranking changed.
            #
            # Re-attach the head's OWN scores in the new order — same multiset of scores,
            # new assignment. The tail keeps its relationship to the head and MMR's
            # normalization sees the distribution it saw before.
            reordered_scores = sorted((h.rrf_score for h in head), reverse=True)
            for hit, s in zip(head, reordered_scores):
                hit.rrf_score = s
            fused = head + fused[n:]
        except Exception as exc:  # noqa: BLE001 — degrade to fused order on rerank failure
            log.warning("kis cascade rerank skipped", error=str(exc))

    # Resolve pts_time (needed by MMR temporal gap + response).
    keys = [(h.video_id, h.frame_idx) for h in fused]
    pts_map = await deps.mongo_repo.batch_pts_time(keys)
    for hit in fused:
        hit.pts_time = pts_map.get((hit.video_id, hit.frame_idx))

    # time_range trim: applied AFTER pts_time resolution, BEFORE MMR.
    fused = _apply_time_range_filter(fused, time_range)

    # MMR diversify. Candidate vectors not re-fetched; temporal gap term handles
    # same-shot redundancy. True visual MMR is a later tuning step.
    # When a per-video cap is set, rank a wider pool first so dropping a video's
    # excess frames still leaves enough distinct-video hits to fill top_k.
    pool_k = top_k if eff_max_per_video <= 0 else min(len(fused), top_k * 4)
    diversified = mmr(
        fused,
        embeddings={},
        lambda_=settings.mmr_lambda,
        gap_seconds=settings.mmr_gap_seconds,
        top_k=max(pool_k, top_k),
    )
    # Per-video cap (lặp-frame guard, interactive UI only), then trim to top_k.
    diversified = _fill_row_budget(
        cap_per_video(diversified, eff_max_per_video), diversified, top_k
    )[:top_k]

    # KIS only, and not for lack of trying elsewhere: QA re-ranks the whole pool by its
    # retrieval x VQA composite and TRAKE re-sorts into temporal order, so both overwrite
    # retrieval rank 1 downstream of here. Measured 26/07 over the 14 QA/TRAKE golds — 0 queries
    # changed, on or off. Widening this gate would be a branch that provably does nothing.
    # ...and not when the VLM reranker ran. That guard exists to stop the TEXT channels
    # from taking rank 1 off the visual channel, which is a statement about fusion, not a
    # statement about this frame. The reranker looked at the pixels of both frames and said
    # the other one matches better — reinstating the dense head over that verdict would
    # leave rank 1, the only position worth 1.0, permanently outside the reranker's reach
    # and make the whole arm unmeasurable. Rerank is off by default, so the shipped path
    # still holds rank 1 exactly as measured on 2026-07-26.
    if settings.protect_dense_head and task_type == "kis" and not eff_kis_rerank:
        dense_head = next(
            (h for h in fused if (h.video_id, h.frame_idx) == dense_best), None
        ) if dense_best else None
        diversified = _restore_dense_head(diversified, dense_head)

    # Last word on rank 1 â€” after the dense-head guard, because it exists to overrule that
    # guard on exactly the frames where one channel's opinion is all the head has. Same gate
    # as the guard: KIS only, and never over a reranker that actually looked at the pixels.
    if task_type == "kis" and not eff_kis_rerank:
        diversified = _yield_lone_head(diversified, settings.yield_lone_head_top_n)

    hits: list[KeyframeHit] = []
    for hit in diversified:
        url = deps.minio_repo.presigned_url(hit.video_id, hit.frame_idx)
        snips = bm25_snippets.get(hit.global_id, {})
        hits.append(
            KeyframeHit(
                global_id=hit.global_id,
                video_id=hit.video_id,
                frame_idx=hit.frame_idx,
                pts_time=hit.pts_time,
                score=hit.rrf_score,
                source_ranks=hit.source_ranks,
                keyframe_url=url,
                objects=[],           # per-hit object lists: future v2 (field exists, not fabricated)
                ocr_snippet=snips.get("ocr"),
                asr_snippet=snips.get("asr"),
            )
        )

    applied = AppliedDecomposition(
        objects=list(entities_used),
        expanded=list(variants) if expand else [],
        query_en=en_da_dung,
    )
    return hits, applied


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def kis_search(
    query: str,
    deps: RetrievalDeps,
    top_k: int = 100,
    use_object_filter: bool = True,
    expand: bool = True,
    task_type: str = "kis",
    objects: list[str] | None = None,
    time_range: tuple[float, float] | None = None,
    text_boost: float | None = None,
    dense_queries: list[str] | None = None,
    multi_query_n: int | None = None,
    kis_rerank: bool | None = None,
    max_per_video: int | None = None,
    expand_confidence_gate: float | None = None,
) -> list[KeyframeHit]:
    """Thin wrapper — drops applied metadata. Positional signature unchanged.

    Existing QA / TRAKE / router callers that call kis_search(query, deps, ...)
    continue to work without modification.
    """
    hits, _ = await _kis_search_core(
        query=query,
        deps=deps,
        top_k=top_k,
        use_object_filter=use_object_filter,
        expand=expand,
        task_type=task_type,
        objects=objects,
        time_range=time_range,
        text_boost=text_boost,
        dense_queries=dense_queries,
        multi_query_n=multi_query_n,
        kis_rerank=kis_rerank,
        max_per_video=max_per_video,
        expand_confidence_gate=expand_confidence_gate,
    )
    return hits


async def kis_search_with_applied(
    query: str,
    deps: RetrievalDeps,
    top_k: int = 100,
    use_object_filter: bool = True,
    expand: bool = True,
    task_type: str = "kis",
    objects: list[str] | None = None,
    time_range: tuple[float, float] | None = None,
    text_boost: float | None = None,
    dense_queries: list[str] | None = None,
    multi_query_n: int | None = None,
    kis_rerank: bool | None = None,
    kis_rerank_top_n: int | None = None,
    max_per_video: int | None = None,
    expand_confidence_gate: float | None = None,
    en_bridge: bool | None = None,
    caption_dense_en: bool | None = None,
    facets: dict[str, float] | None = None,
    query_en: str | None = None,
    pham_vi: list[str] | None = None,
) -> tuple[list[KeyframeHit], AppliedDecomposition]:
    """Full pipeline result including applied decomposition metadata."""
    return await _kis_search_core(
        query=query,
        deps=deps,
        top_k=top_k,
        use_object_filter=use_object_filter,
        expand=expand,
        task_type=task_type,
        objects=objects,
        time_range=time_range,
        text_boost=text_boost,
        dense_queries=dense_queries,
        multi_query_n=multi_query_n,
        kis_rerank=kis_rerank,
        kis_rerank_top_n=kis_rerank_top_n,
        max_per_video=max_per_video,
        expand_confidence_gate=expand_confidence_gate,
        en_bridge=en_bridge,
        caption_dense_en=caption_dense_en,
        facets=facets,
        query_en=query_en,
        pham_vi=pham_vi,
    )
