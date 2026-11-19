"""Elasticsearch lexical search — BM25 over text indices + object filtering.

Implements the :class:`~app.repository.interfaces.LexicalSearcher` Protocol.
The sync ``elasticsearch.Elasticsearch`` client is wrapped in ``asyncio.to_thread``
so the request path stays async. The ASR / OCR / caption indices may not exist
yet (ingestion is staged) — missing-index and connection errors degrade to ``[]``
rather than crashing the search request.
"""
from __future__ import annotations

import asyncio
from typing import Sequence

from app.core.logger import get_logger
from app.core.settings import Settings
from app.schema.agent import RankerHit

log = get_logger(__name__)


class ChannelIndexAbsentError(RuntimeError):
    """Raised when a search queried indices and NONE of them exist in the cluster.

    Every ``client.search(...)`` call in this module sets ``ignore_unavailable=True``
    so a missing ASR/OCR/caption/object index never raises — the request just
    searches whatever indices DO exist and comes back with 0 hits, which then
    reads identically to "the index exists and has zero matching docs" (see
    ``app.service.search.channel_health``). ``_shards.total == 0`` is the one
    signal an ES response carries that tells the two apart: no shard was searched
    at all, meaning every requested index/alias is missing. Raising it here —
    instead of silently returning the empty response — routes "index missing"
    through each caller's existing except-Exception -> channel_health.record_error
    path, so /health shows the channel as BROKEN instead of merely empty. Every
    other exception path (real connection errors, etc.) is untouched, and the
    final return value to callers is unchanged ([] either way).
    """


def _raise_if_all_indices_absent(resp: dict, requested: Sequence[str]) -> None:
    """Raise :class:`ChannelIndexAbsentError` iff no shard was searched.

    Only fires when the response explicitly carries ``_shards.total == 0`` — a
    hand-built response missing the ``_shards`` key entirely (as unit-test
    fixtures often are) is treated as "unknown", never as "absent", so this
    never fires against a stub response.
    """
    shards = resp.get("_shards")
    if shards is not None and shards.get("total", 1) == 0:
        raise ChannelIndexAbsentError(
            f"no shard searched — index(es) absent: {list(requested)}"
        )


def _frame_idx_from(source: dict, global_id: str) -> int:
    """Read frame_idx from _source, else parse the global_id suffix.

    global_id format is f"{video_id}_{frame_idx:08d}" so the trailing token
    after the last underscore is the zero-padded frame index.
    """
    fidx = source.get("frame_idx")
    if fidx is not None:
        return int(fidx)
    return int(global_id.rsplit("_", 1)[1])


def _collapse_object_hits(
    es_hits: list[dict],
    required: Sequence[str],
    require_all: bool,
    top_k: int,
    source: str = "object",
) -> list[RankerHit]:
    """Collapse per-detection object hits into per-keyframe RankerHits (pure).

    The objects index stores ONE doc per detection (one ``class_entity`` each),
    so "keyframe contains ALL entities" cannot be a per-doc bool ``must`` — a
    single detection is never two entities at once. AND must be evaluated at the
    keyframe level: group detections by global_id, track the entity set each
    keyframe carries, keep the max detection score, and (when require_all) drop
    keyframes whose entity set does not cover every required entity.
    """
    required_set = {e for e in required if e}
    grouped: dict[str, dict] = {}
    for h in es_hits:
        src = h.get("_source", {})
        gid = src.get("global_id")
        vid = src.get("video_id")
        if gid is None or vid is None:
            continue
        gid = str(gid)
        score = float(h.get("_score") or 0.0)
        entry = grouped.get(gid)
        if entry is None:
            entry = {
                "video_id": str(vid),
                "frame_idx": _frame_idx_from(src, gid),
                "score": score,
                "entities": set(),
            }
            grouped[gid] = entry
        elif score > entry["score"]:
            entry["score"] = score
        entity = src.get("class_entity")
        if entity is not None:
            entry["entities"].add(str(entity))

    kept = [
        (gid, entry)
        for gid, entry in grouped.items()
        if not (require_all and not required_set.issubset(entry["entities"]))
    ]
    kept.sort(key=lambda kv: kv[1]["score"], reverse=True)
    return [
        RankerHit(
            global_id=gid,
            video_id=entry["video_id"],
            frame_idx=entry["frame_idx"],
            score=entry["score"],
            rank=i,
            source=source,
        )
        for i, (gid, entry) in enumerate(kept[:top_k])
    ]


class ElasticRepository:
    """Lexical searcher backed by a sync Elasticsearch client (lazy-cached)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client = None  # cached on first use

    def _get_client(self):
        """Lazily build + cache the sync ES client (deps imported lazily)."""
        if self._client is None:
            from migration.common import get_es_client

            self._client = get_es_client(self._settings)
        return self._client

    # -- BM25 multi-index --------------------------------------------------

    async def bm25_search(
        self,
        text: str,
        indices: Sequence[str],
        top_k: int = 300,
        source: str = "bm25",
    ) -> list[RankerHit]:
        """Multi-match BM25 across the given indices. Missing indices ignored.

        No per-index boost by design — see the LexicalSearcher protocol. Channel
        weighting lives in the fusion facet prior, which reads rank, not score.
        """
        if not text or not indices:
            return []
        try:
            resp = await asyncio.to_thread(self._bm25_sync, text, indices, top_k)
        except ChannelIndexAbsentError as exc:  # every requested index is missing
            log.warning("bm25_search index absent", error=str(exc), indices=list(indices))
            raise
        except Exception as exc:  # NotFoundError / connection error → degrade
            log.warning("bm25_search failed", error=str(exc), indices=list(indices))
            return []

        hits: list[RankerHit] = []
        rank = 0
        for h in resp.get("hits", {}).get("hits", []):
            src = h.get("_source", {})
            gid = src.get("global_id")
            vid = src.get("video_id")
            fidx = src.get("frame_idx")
            # These indices may be unpopulated; skip rows lacking join keys.
            if gid is None or vid is None or fidx is None:
                continue
            # ES highlight returns a list of fragments per field; take the first.
            # _index tells us which channel matched (OCR vs ASR vs captions).
            snippet: str | None = h.get("highlight", {}).get("text", [None])[0]
            idx: str | None = h.get("_index")
            hits.append(
                RankerHit(
                    global_id=str(gid),
                    video_id=str(vid),
                    frame_idx=int(fidx),
                    score=float(h.get("_score") or 0.0),
                    rank=rank,
                    source=source,
                    text_snippet=snippet,
                    snippet_kind=idx,
                )
            )
            rank += 1
        return hits

    # -- channel text around a frame (QA grounding) ------------------------

    async def channel_text_window(
        self, video_id: str, frame_idx: int, span: int = 600, per_index: int = 8,
        include_caption: bool | None = None,
    ) -> str:
        """OCR / ASR / caption text near one frame, formatted for an answering prompt.

        QA asks about things written on screen or said aloud, and we already extract both.
        Measured 2026-08-05 on the five BTC QA queries: three have the gold answer sitting in
        this text, once at the gold frame itself and twice within 150 frames of it — a caption
        naming the commune, an OCR of the recipe heading, an OCR of the exercise statement.
        Answering from the frame image alone cannot see any of it.

        ``span`` is wide on purpose: the answer often sits on a neighbouring keyframe rather
        than the one retrieval picked (the two rescued queries were 128 and 150 frames off).

        The CAPTION channel is OFF by default (``qa_context_caption``). Measured 2026-08-22 on
        50 real frames: the window is 815 tokens and caption alone is 431 of them, worth 8.3s
        of a 40s QA round. Scored on the gold rows over 20 frames each, dropping it lost no
        answer — the answers live in on-screen text and speech, which is what QA asks about.
        Dropping it also removes one index from the query below, so the ES call shrinks too.
        """
        if not video_id:
            return ""
        s = self._settings
        named = [
            ("OCR", s.es_index_ocr),
            ("ASR", s.es_index_asr),
        ]
        # include_caption=None = theo setting QA (tiết kiệm token chấm bài); truyền True/False
        # thì đè — đường /context-text cho người soi luôn bật caption vì màn hình không trả tiền token.
        hien_caption = getattr(s, "qa_context_caption", False) if include_caption is None else include_caption
        if hien_caption:
            named.append(("CAPTION", s.es_index_captions))
        try:
            resp = await asyncio.to_thread(
                self._window_sync, [i for _, i in named], video_id, frame_idx, span, per_index
            )
        except Exception as exc:  # NotFoundError / connection error → answer without grounding
            log.warning("channel_text_window failed", error=str(exc), video_id=video_id)
            return ""

        # Keep the docs NEAREST the frame, per channel. Truncating by ES `size` instead would
        # silently return the earliest part of the window: one size budget shared across three
        # indices, sorted by ascending frame, drops the centre. That bug shipped and cost a
        # whole measurement round - the text came back long and real-looking, just from the
        # wrong end of the span.
        by_index: dict[str, list[tuple[int, str]]] = {}
        for h in resp.get("hits", {}).get("hits", []):
            src = h.get("_source", {})
            text = (src.get("text") or src.get("text_raw") or src.get("caption") or "").strip()
            if not text:
                continue
            try:
                fidx = int(src.get("frame_idx"))
            except (TypeError, ValueError):
                continue
            bucket = by_index.setdefault(str(h.get("_index") or ""), [])
            if not any(t == text for _, t in bucket):
                bucket.append((fidx, text))

        blocks = []
        for label, index in named:
            docs = by_index.get(index) or []
            if not docs:
                continue
            nearest = sorted(docs, key=lambda d: abs(d[0] - frame_idx))[:per_index]
            lines = [f"  [{f}] {t}" for f, t in sorted(nearest)]
            blocks.append(f"### {label}\n" + "\n".join(lines))
        return "\n\n".join(blocks)

    def _window_sync(
        self, indices: Sequence[str], video_id: str, frame_idx: int, span: int, per_index: int
    ) -> dict:
        client = self._get_client()
        return client.search(
            index=",".join(indices),
            ignore_unavailable=True,
            # Fetch the whole window, then trim to the nearest per channel in Python. A ±600
            # window holds roughly 17 keyframes per channel; this leaves generous headroom so
            # the cap never decides WHICH part of the window survives.
            size=max(per_index * len(indices), 300),
            query={
                "bool": {
                    "must": [{"term": {"video_id": video_id}}],
                    "filter": [
                        {"range": {"frame_idx": {"gte": frame_idx - span, "lte": frame_idx + span}}}
                    ],
                }
            },
            sort=[{"frame_idx": "asc"}],
        )

    def _bm25_sync(self, text: str, indices: Sequence[str], top_k: int) -> dict:
        client = self._get_client()
        resp = client.search(
            index=",".join(indices),
            ignore_unavailable=True,  # absent indices don't raise — see _raise_if_all_indices_absent
            query={
                # match on the single indexed `text` field — NOT multi_match over fields:["*"]
                # with fuzziness:AUTO. AUTO-fuzzy over a long multi-sentence VN query blew
                # Lucene's automaton ("Term too complex", HTTP 500) and silently killed the
                # whole lexical channel (OCR/ASR/caption -> 0 hits). Plain BM25 match on the
                # VN text is correct + crash-free; "*" also wrongly matched keyword/id fields.
                "match": {"text": {"query": text}}
            },
            size=top_k,
            # Return the matched text fragment alongside each hit (plain text, no <em>).
            # One fragment of ~160 chars per field — free, same round-trip.
            highlight={
                "fields": {"text": {"fragment_size": 160, "number_of_fragments": 1}},
                "pre_tags": [""],
                "post_tags": [""],
            },
        )
        _raise_if_all_indices_absent(resp, indices)
        return resp

    # -- Dense text kNN ----------------------------------------------------

    async def knn_search(
        self,
        vector: Sequence[float],
        index: str,
        top_k: int = 300,
        source: str = "dense_text",
    ) -> list[RankerHit]:
        """Approximate kNN over a ``dense_vector`` index. Missing index → empty, never raises.

        Lives here rather than in Milvus because the text this searches already sits in
        Elasticsearch and the local run has no Milvus; ES 8 does HNSW natively, so the extra
        channel costs no extra service.
        """
        if not len(vector) or not index:
            return []
        try:
            resp = await asyncio.to_thread(self._knn_sync, list(vector), index, top_k)
        except ChannelIndexAbsentError as exc:  # the requested index is missing
            log.warning("knn_search index absent", error=str(exc), index=index)
            raise
        except Exception as exc:  # NotFoundError / connection error → degrade like BM25 does
            log.warning("knn_search failed", error=str(exc), index=index)
            return []

        hits: list[RankerHit] = []
        for rank, h in enumerate(resp.get("hits", {}).get("hits", [])):
            src = h.get("_source", {})
            gid, vid, fidx = src.get("global_id"), src.get("video_id"), src.get("frame_idx")
            if gid is None or vid is None or fidx is None:
                continue
            hits.append(
                RankerHit(
                    global_id=str(gid),
                    video_id=str(vid),
                    frame_idx=int(fidx),
                    score=float(h.get("_score") or 0.0),
                    rank=rank,
                    source=source,
                    text_snippet=src.get("text"),
                    snippet_kind=h.get("_index"),
                )
            )
        return hits

    def _knn_sync(self, vector: list[float], index: str, top_k: int) -> dict:
        client = self._get_client()
        resp = client.search(
            index=index,
            ignore_unavailable=True,
            knn={
                "field": "vector",
                "query_vector": vector,
                "k": top_k,
                # Candidates per shard before the top-k cut. Wider than k so recall does not
                # depend on which shard a keyframe landed on.
                "num_candidates": max(top_k * 2, 100),
            },
            size=top_k,
            source_excludes=["vector"],  # 1024 floats per hit, never read on the response path
        )
        _raise_if_all_indices_absent(resp, [index])
        return resp

    # -- Object entity filtering -------------------------------------------

    async def object_search(
        self,
        entities: Sequence[str],
        require_all: bool = True,
        top_k: int = 300,
        source: str = "object",
    ) -> list[RankerHit]:
        """Filter the objects index by class_entity (AND if require_all else OR).

        The ES query always OR-fetches detections for any required entity; AND
        vs OR semantics are then resolved per keyframe in ``_collapse_object_hits``
        (a per-doc bool ``must`` can't express keyframe-level AND — see that
        function's docstring).
        """
        if not entities:
            return []
        try:
            resp = await asyncio.to_thread(self._object_sync, entities, top_k)
        except ChannelIndexAbsentError as exc:  # the objects index is missing
            log.warning("object_search index absent", error=str(exc), n_entities=len(entities))
            raise
        except Exception as exc:  # index-not-found / connection error → degrade
            log.warning("object_search failed", error=str(exc), n_entities=len(entities))
            return []

        es_hits = resp.get("hits", {}).get("hits", [])
        return _collapse_object_hits(es_hits, entities, require_all, top_k, source)

    def _object_sync(self, entities: Sequence[str], top_k: int) -> dict:
        client = self._get_client()
        # OR-fetch every detection matching any required entity; keyframe-level
        # AND/OR is applied in Python over the grouped results.
        clauses = [{"term": {"class_entity": e}} for e in entities]
        resp = client.search(
            index=self._settings.es_index_objects,
            ignore_unavailable=True,
            query={"bool": {"should": clauses, "minimum_should_match": 1}},
            # Over-fetch: many detections per keyframe collapse to one hit later.
            size=top_k * 20,
        )
        _raise_if_all_indices_absent(resp, [self._settings.es_index_objects])
        return resp
