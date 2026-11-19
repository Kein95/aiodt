"""Canonical directory layout constants — single source of truth.

Both `extract.flows.*` (writers) and `migration.*` (readers) MUST import
these constants so output/input paths never drift. Adding a stage? Add
its sub-name here exactly once.

Convention: hyphen-case, matches BTC HF-rename layout. No trailing
slashes. No leading dots.
"""
from __future__ import annotations

# -- Path A (BTC pre-computed import) ----------------------------------------
CLIP_FEATURES_SUB = "clip-features"
MAP_KEYFRAMES_SUB = "map-keyframes"
OBJECTS_SUB = "objects"
MEDIA_INFO_SUB = "media-info"
KEYFRAMES_SUB = "keyframes"

# -- Path B (K-series full extraction) ---------------------------------------
EMBEDDINGS_PE_CORE_SUB = "embeddings-pe-core"
TRANSCRIPTS_SUB = "transcripts"
OCR_SUB = "ocr"
OBJECTS_YOLO_SUB = "objects-yolo"  # YOLO12 detections (K-series only)
CAPTIONS_SUB = "captions"
SCENES_SUB = "scenes"
SUMMARIES_SUB = "summaries"

# Sanity export so callers can iterate (used by tests and audit tooling).
ALL_SUBS: tuple[str, ...] = (
    CLIP_FEATURES_SUB,
    MAP_KEYFRAMES_SUB,
    OBJECTS_SUB,
    MEDIA_INFO_SUB,
    KEYFRAMES_SUB,
    EMBEDDINGS_PE_CORE_SUB,
    TRANSCRIPTS_SUB,
    OCR_SUB,
    OBJECTS_YOLO_SUB,
    CAPTIONS_SUB,
    SCENES_SUB,
    SUMMARIES_SUB,
)
