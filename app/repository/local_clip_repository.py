"""In-memory CLIP-B/32 index over BTC-provided keyframe features — no Docker/Milvus.

Loads the official ``clip-features-32`` ``.npy`` (512-dim, one row per keyframe)
joined with ``map-keyframes`` (``n, pts_time, fps, frame_idx``) for a single
group (e.g. L21). The i-th feature row aligns with the i-th csv row, whose 1-based
position ``n`` is also the on-disk JPG name (``001.jpg``). Provides drop-in
replacements for the three deps the KIS path needs when the stores are down:

  * :class:`LocalClipDenseSearcher` — the dense ANN channel (cosine over the matrix)
  * :class:`LocalPtsRepository`    — ``batch_pts_time`` from the loaded csv
  * :class:`LocalKeyframeUrlRepository` — a static URL the keyframe route serves

Real BTC vectors + real query encoding + real keyframes → real results (no mock).
"""
from __future__ import annotations

import asyncio
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from app.core.logger import get_logger
from app.schema.agent import RankerHit
from extract.common.btc_paths import find_artifact_root, find_artifact_root_any, resolve_data_dir
from extract.common.global_id import make_global_id  # canonical cross-store join key (SSOT)

log = get_logger(__name__)

# repo root: app/repository/<file>.py → parents[2]
_ROOT = Path(__file__).resolve().parents[2]
# Corpus root, env-overridable so the 97 GB data can live on an external SSD while the
# repo stays on the system drive (e.g. AIC_DATA_DIR="<local DATA AIC 2025>"). Every path below
# (_SOURCES, _KEYFRAME_ROOTS, and PeCoreCorpus' _PE_FEATS) derives from _DATA, so one
# override redirects CLIP+PE-Core features, map-keyframes and keyframe JPGs together.
# AIC_DATA_DIR is the canonical var (extract/ingest + tests use it); AIC_DATA_ROOT is a
# legacy alias. Read from os.environ (a real env var / setx), NOT .env — .env is parsed
# into Settings, not os.environ.
#
# Delegated to the shared resolver rather than re-deriving it here. This block used to
# inline the same lookup with `DATA AIC 2025` as its own fallback; when the corpus was
# split into a K store and an L store, every private copy of that fallback kept pointing
# at K while the shared resolver moved on. The copy in keyframe_neighbor_expansion did
# exactly that and silently served K-only map-keyframes for the whole of round 1.
_DATA = resolve_data_dir()

# CLIP-B/32 features + their map-keyframes CSVs. Since the 2026-07-24 modality-first
# reorg both are single folders spanning all 30 groups (K01-K20 + L21-L30). Resolved via
# find_artifact_root so the flat layout AND the older wrapped one
# (`video batch N/clip-features-32-*/clip-features-32`) both keep working; the canonical
# flat path is the fallback so a 'nothing to index' error still names the expected place.
_CLIP_DIR = find_artifact_root(_DATA, "clip-features-32") or (_DATA / "clip-features-32")
_MK_DIR = find_artifact_root_any(_DATA, ["map-keyframes"], must_contain_glob="*.csv") or (_DATA / "map-keyframes")
_SOURCES: tuple[tuple[Path, Path], ...] = ((_CLIP_DIR, _MK_DIR),)

# All 30 keyframe groups (K+L) live under one root:
#   keyframe/Keyframes_<G>/keyframes/<video>/<n:03d>.jpg
_KEYFRAME_ROOTS: tuple[Path, ...] = (_DATA / "keyframe",)


def keyframe_jpg_path(video_id: str, seq: int) -> Path:
    """On-disk JPG for a (video, 1-based keyframe seq), e.g. Keyframes_L21/keyframes/L21_V001/001.jpg.

    All 30 groups (K+L) live under ``keyframe/``; the on-disk path is returned when
    present, else the canonical ``keyframe/`` path so callers get a clear miss.
    """
    prefix = video_id.split("_")[0]
    rel = Path(f"Keyframes_{prefix}") / "keyframes" / video_id / f"{seq:03d}.jpg"
    for root in _KEYFRAME_ROOTS:
        candidate = root / rel
        if candidate.is_file():
            return candidate
    return _KEYFRAME_ROOTS[0] / rel


def media_info_root() -> Path:
    """Thư mục chứa toàn bộ tệp media-info của BTC (một JSON mỗi video)."""
    return _DATA / "media-info"


def media_info_path(video_id: str) -> Path:
    """BTC's per-video YouTube metadata (watch_url, title, length): ``media-info/<vid>.json``."""
    return media_info_root() / f"{video_id}.json"


def map_keyframes_path(video_id: str) -> Path:
    """BTC's keyframe→timestamp table for one video: ``map-keyframes/<vid>.csv``."""
    return _MK_DIR / f"{video_id}.csv"


def kho_text_dir(channel: str) -> Path:
    """Thư mục jsonl của một kênh (`ocr`/`captions`/`asr`) trong kho text theo frame.

    Tên/thứ tự layout KHÁC NHAU giữa máy local và server nên phải dò: local giữ
    ``results/kho-l21-l30/``; trên server kho nằm trong zip ``ocr-asr-caption/``
    (HF DATA repo) hoặc ngay ``results/`` trên Drive của Colab. Biến môi trường
    ``KHO_TEXT_DIR`` đè tất cả — notebook gán vào là app tìm thấy không cần đụng code.
    Dò theo thứ tự, thư mục ĐẦU TIÊN có file .jsonl thắng; không nơi nào có thì trả
    layout mặc định (endpoint sẽ trả rỗng — thật thà hơn đoán mò).
    """
    da = _KHO_DIR_CACHE.get(channel)
    if da is not None:
        return da
    ung_cu = [
        Path(os.environ["KHO_TEXT_DIR"]) / channel if os.environ.get("KHO_TEXT_DIR") else None,
        _DATA / "results" / "kho-l21-l30" / channel,
        _DATA / "ocr-asr-caption" / "kho-l21-l30" / channel,
        _DATA / "ocr-asr-caption" / channel,
        _DATA / "results" / channel,
        _DATA / channel,
    ]
    for d in ung_cu:
        if d is not None and d.is_dir() and any(d.glob("*.jsonl")):
            _KHO_DIR_CACHE[channel] = d
            return d
    return ung_cu[1]  # mặc định: layout local (chưa có dữ liệu → trả rỗng)


_KHO_DIR_CACHE: dict[str, Path] = {}


def kho_text_path(channel: str, video_id: str) -> Path:
    """File jsonl của một video trong kho text: OCR+caption mỗi dòng một `frame_idx` rõ;
    ASR mỗi video một dòng `segments` cửa sổ 30s — khớp frame phải qua pts_time."""
    return kho_text_dir(channel) / f"{video_id}.jsonl"


def _video_has_images(video_id: str) -> bool:
    prefix = video_id.split("_")[0]
    sub = Path(f"Keyframes_{prefix}") / "keyframes" / video_id
    return any((root / sub).is_dir() for root in _KEYFRAME_ROOTS)


def _missing_features_message(feature_dirs: Sequence[Path], group: str) -> str:
    """Actionable 'nothing to index' diagnostic — names which feature dir is missing / empty.

    The heavy ``*.npy`` feature dirs are gitignored and pulled separately, so the usual cause of
    an empty corpus is 'not pulled / misplaced', not a code bug. Say so, precisely.
    """
    lines = [f"no keyframe features for group {group!r} — nothing to index."]
    for d in feature_dirs:
        if d.is_dir():
            lines.append(f"  {d} : exists, {len(list(d.glob('*.npy')))} .npy")
        else:
            lines.append(f"  {d} : MISSING (dir not found)")
    lines.append("  -> pull the feature dir (see DATA AIC 2025/DATA-MANIFEST.md) or set the env override;")
    lines.append("     require_images=True also needs the keyframe JPGs under keyframe/.")
    return "\n".join(lines)


class ClipCorpus:
    """Loaded matrix + per-row metadata for one group, with (vid,frame)→(seq,pts) maps."""

    def __init__(self, group: str, require_images: bool = True) -> None:
        self._ingest(self._iter_sources(group, require_images), group)

    def _feature_dirs(self) -> list[Path]:
        """Feature dirs this corpus reads — used for a precise 'nothing to index' error."""
        return [fd for fd, _ in _SOURCES]

    def _iter_sources(self, group: str, require_images: bool):
        """Yield ``(video_id, feature_matrix, frame_idx_list, pts_list)`` per video.

        CLIP-B/32 features and their map-keyframes CSVs live in one merged dir each
        (all 30 groups); the i-th feature row aligns with the i-th csv row.
        PeCoreCorpus overrides this to read 1280-d features from a single dir.
        """
        # "all"/"*"/"" → every video with local images (L21-L30 + K01-K20); else one group.
        pattern = "*.npy" if group.strip().lower() in ("all", "*", "") else f"{group}_*.npy"
        for feat_dir, mk_dir in _SOURCES:
            if not feat_dir.is_dir():
                continue
            for npy in sorted(feat_dir.glob(pattern)):
                vid = npy.stem
                if require_images and not _video_has_images(vid):
                    continue
                mk = mk_dir / f"{vid}.csv"
                if not mk.exists():
                    continue
                arr = np.load(npy).astype(np.float32)
                df = pd.read_csv(mk)
                yield vid, arr, df["frame_idx"].tolist(), df["pts_time"].tolist()

    def _ingest(self, source_stream, group: str) -> None:
        """Build matrix + metadata from a ``(vid, arr, frame_idx, pts)`` stream.

        Row i of each video's feature matrix is its i-th keyframe in seq order,
        aligned to csv row i → (frame_idx, pts). Vectors are L2-normalized for
        cosine search; dimension-agnostic (512-d CLIP or 1280-d PE-Core).
        """
        feats: list[np.ndarray] = []
        self.rows: list[tuple[str, int, int, float]] = []  # (video_id, frame_idx, seq, pts_time)
        self._meta: dict[tuple[str, int], tuple[int, float]] = {}  # (vid,frame)→(seq,pts)

        for vid, arr, frame_idx, pts in source_stream:
            n = min(len(frame_idx), arr.shape[0])
            arr = arr[:n]
            arr = arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-8)
            feats.append(arr)
            for i in range(n):
                fi, pt = int(frame_idx[i]), float(pts[i])
                self.rows.append((vid, fi, i + 1, pt))
                self._meta[(vid, fi)] = (i + 1, pt)

        if not feats:
            raise RuntimeError(_missing_features_message(self._feature_dirs(), group))
        self.matrix = np.vstack(feats)  # (N, dim) normalized fp32
        self.n_videos = len({r[0] for r in self.rows})

        # Reverse map: global_id → row index in self.matrix / self.rows.
        # Canonical padded key (extract/common/global_id.py) — same format LocalClipDenseSearcher
        # emits AND the ES/object channels use, so RRF fuses local-dense with them. Previously
        # unpadded ("{vid}_{frame_idx}") → cross-channel hits never merged (the F3 padding split).
        self._gid_to_row: dict[str, int] = {
            make_global_id(vid, fi): i for i, (vid, fi, _seq, _pt) in enumerate(self.rows)
        }

        # Per-video keyframes sorted by frame_idx — for the filmstrip (surrounding frames).
        self.video_frames: dict[str, list[tuple[int, int, float]]] = {}  # vid → [(frame_idx, seq, pts)]
        for vid, fi, seq, pt in self.rows:
            self.video_frames.setdefault(vid, []).append((fi, seq, pt))
        for seq_list in self.video_frames.values():
            seq_list.sort()
        log.info("clip_corpus.loaded", group=group, vectors=len(self.rows), videos=self.n_videos)

    def pts_of(self, video_id: str, frame_idx: int) -> float | None:
        meta = self._meta.get((video_id, frame_idx))
        return meta[1] if meta else None

    def seq_of(self, video_id: str, frame_idx: int) -> int | None:
        meta = self._meta.get((video_id, frame_idx))
        return meta[0] if meta else None

    def gid_to_row(self, global_id: str) -> int | None:
        """Return the matrix row index for a given global_id, or None if absent."""
        return self._gid_to_row.get(global_id)

    def surrounding(self, video_id: str, center_frame: int, count: int = 7) -> list[dict]:
        """``count`` real adjacent keyframes around ``center_frame`` (the filmstrip).

        Centered on the nearest keyframe to ``center_frame``; returns frame_idx,
        pts_time, the keyframe URL, and a label relative to center (e.g. "+1.5s").
        """
        frames = self.video_frames.get(video_id)
        if not frames:
            return []
        ci = min(range(len(frames)), key=lambda i: abs(frames[i][0] - center_frame))
        half = count // 2
        hi = min(len(frames), max(ci + half + 1, count))
        lo = max(0, hi - count)
        hi = min(len(frames), lo + count)
        center_pts = frames[ci][2]
        out: list[dict] = []
        for i in range(lo, hi):
            fi, seq, pts = frames[i]
            rel = pts - center_pts
            label = "Gốc (0s)" if i == ci else f"{'+' if rel >= 0 else ''}{rel:.1f}s"
            out.append(
                {
                    "frame_idx": fi,
                    "timestamp": pts,
                    "image_url": f"/api/v1/keyframe/{video_id}/{seq}",
                    "label": label,
                }
            )
        return out


class LocalClipDenseSearcher:
    """DenseSearcher over a :class:`ClipCorpus` — cosine top-k, ``collection`` ignored."""

    def __init__(self, corpus: ClipCorpus) -> None:
        self._c = corpus

    def _sync_search(self, query_vector: Sequence[float], top_k: int, source: str) -> list[RankerHit]:
        q = np.asarray(query_vector, dtype=np.float32)
        scores = self._c.matrix @ q
        k = min(top_k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        out: list[RankerHit] = []
        for rank, i in enumerate(top):
            vid, frame_idx, _seq, _pts = self._c.rows[i]
            out.append(
                RankerHit(
                    global_id=make_global_id(vid, frame_idx),  # canonical padded join key (SSOT)
                    video_id=vid,
                    frame_idx=frame_idx,
                    score=float(scores[i]),
                    rank=rank,
                    source=source,
                )
            )
        return out

    async def search(
        self,
        collection: str,
        query_vector: Sequence[float],
        top_k: int = 300,
        ef: int = 128,
        source: str = "dense",
    ) -> list[RankerHit]:
        if query_vector is None or len(query_vector) == 0:
            return []
        try:
            return await asyncio.to_thread(self._sync_search, query_vector, top_k, source)
        except Exception as exc:  # noqa: BLE001 — degrade, never crash the request path
            log.warning("local_clip.search_failed", source=source, error=str(exc))
            return []

    async def get_vector(self, collection: str, global_id: str) -> list[float] | None:
        """Fetch the stored embedding for ``global_id`` from the in-memory index.

        ``collection`` is ignored — the corpus holds a single flat matrix.
        Returns None when the global_id is not present (no crash).
        """
        i = self._c.gid_to_row(global_id)
        return None if i is None else self._c.matrix[i].tolist()


class LocalPtsRepository:
    """Mongo-shaped ``batch_pts_time`` served from the loaded csv (no DB)."""

    def __init__(self, corpus: ClipCorpus) -> None:
        self._c = corpus

    async def batch_pts_time(
        self, keys: list[tuple[str, int]]
    ) -> dict[tuple[str, int], float | None]:
        return {(vid, fi): self._c.pts_of(vid, fi) for vid, fi in keys}


class LocalKeyframeUrlRepository:
    """MinIO-shaped ``presigned_url`` → a path the keyframe route serves by seq."""

    def __init__(self, corpus: ClipCorpus) -> None:
        self._c = corpus

    def presigned_url(self, video_id: str, frame_idx: int) -> str | None:
        seq = self._c.seq_of(video_id, frame_idx)
        if seq is None:
            return None
        return f"/api/v1/keyframe/{video_id}/{seq}"

    def surrounding(self, video_id: str, center_frame: int, count: int = 7) -> list[dict]:
        return self._c.surrounding(video_id, center_frame, count)

    def get_keyframe_bytes(self, video_id: str, frame_idx: int) -> bytes | None:
        """JPEG bytes for (video, frame) — the QA path sends these to the vision chain."""
        seq = self._c.seq_of(video_id, frame_idx)
        if seq is None:
            return None
        path = keyframe_jpg_path(video_id, seq)
        return path.read_bytes() if path.is_file() else None
