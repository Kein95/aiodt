"""Path resolver helpers for BTC pre-computed artifacts.

Handles dual naming conventions:
- HF-rename layout: parent/clip-features-32/
- Local-extract layout: parent/clip-features-32-aic25-b1/clip-features-32/

Per Workflow #3 finding: both naming patterns must be supported transparently.
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path


def find_artifact_root(parent: Path, inner_name: str, max_depth: int = 3) -> Path | None:
    """Find artifact subfolder handling both HF-rename and local-extract layouts.

    Args:
        parent: Root directory to search under.
        inner_name: Canonical subfolder name (e.g. "clip-features-32").
        max_depth: Max relative-path depth to consider when scanning.

    Returns:
        Path to the artifact directory if found, else None.
    """
    if not parent.exists():
        return None
    direct = parent / inner_name
    if direct.exists():
        return direct
    for candidate in parent.rglob(inner_name):
        if candidate.is_dir():
            try:
                rel = candidate.relative_to(parent).parts
            except ValueError:
                continue
            if len(rel) <= max_depth:
                return candidate
    return None


def _candidate_dirs(parent: Path, inner_name: str, max_depth: int) -> list[Path]:
    """All dirs named inner_name under parent within max_depth (direct first)."""
    out: list[Path] = []
    direct = parent / inner_name
    if direct.is_dir():
        out.append(direct)
    for candidate in parent.rglob(inner_name):
        if candidate.is_dir() and candidate != direct:
            try:
                rel = candidate.relative_to(parent).parts
            except ValueError:
                continue
            if len(rel) <= max_depth:
                out.append(candidate)
    return out


def find_artifact_root_any(
    parent: Path,
    inner_names: list[str],
    max_depth: int = 3,
    must_contain_glob: str | None = None,
) -> Path | None:
    """First alias match, optionally verified by content (batch-2 drift fix).

    Batch 1 ships `map-keyframes-aic25-b1/map-keyframes/*.csv`, but batch 2
    ships `map-keyframes-b2/map-keyframes-b2/*.csv` — the inner dir repeats
    the OUTER name, so a pure name match can return the outer (empty) shell.
    Pass e.g. ``must_contain_glob="*.csv"`` to require a direct content hit;
    candidates failing the check are skipped in favor of deeper matches.
    """
    if not parent.exists():
        return None
    for name in inner_names:
        for candidate in _candidate_dirs(parent, name, max_depth):
            if must_contain_glob is None:
                return candidate
            if next(candidate.glob(must_contain_glob), None) is not None:
                return candidate
    return None


def resolve_data_dir(env_var: str = "AIC_DATA_DIR") -> Path:
    """Resolve the root data directory from env var, with repo-relative fallback.

    Honors ``env_var`` (default ``AIC_DATA_DIR``, the canonical var) or the legacy
    ``AIC_DATA_ROOT`` alias, so the app and extract/ingest resolve to one corpus root.

    With neither set, prefer the repo-relative ``DATA AIC 2026/`` corpus and fall back to
    ``DATA AIC 2025/``. The corpus was split in two on 2026-08-04 — 2025 holds K01-K20, 2026
    holds L21-L30 — and this function returns ONE root, so whichever name it picks is the only
    group anything downstream can see. Preferring 2025 silently confined every caller to K:
    ``keyframe_neighbor_expansion`` read 605 K-only map-keyframes CSVs, returned no neighbours
    for a single L video, and the whole insertion step became a no-op across the entire
    round-1 scope while a 54-cell radius/head/protect sweep reported one identical score.
    Nothing raised; an empty result is indistinguishable from "this parameter does not help".

    ``.env`` cannot fix this: these are raw ``os.environ`` reads, while ``.env`` is parsed by
    pydantic-settings for ``Settings`` fields only, and nothing in ``app/`` or ``scripts/``
    calls ``load_dotenv``. Setting ``AIC_DATA_ROOT`` there has no effect on this function.

    An env var naming a directory that does not exist is treated as stale and warned about
    rather than obeyed. These vars routinely outlive the thing they point at: a process
    inherits its environment at launch, so an editor started before the corpus moved keeps
    handing every child shell the old path, and the corpus itself has lived on a removable
    drive. Both happened on 2026-08-05 — the env still named a store on a drive that was no
    longer mounted, so obeying it resolved every artifact lookup to nothing while a complete
    copy sat in the repo. Falling through costs nothing when the path is real.

    Args:
        env_var: Environment variable name holding the data root path.

    Returns:
        Path to the data root (existence not guaranteed — caller must check).
    """
    # btc_paths.py is extract/common/ → parents[2] is the repo root.
    repo = Path(__file__).resolve().parents[2]
    raw = os.environ.get(env_var) or os.environ.get("AIC_DATA_ROOT")
    if raw:
        chosen = Path(raw).expanduser().resolve()
        if chosen.is_dir():
            return chosen
        warnings.warn(
            f"{env_var}/AIC_DATA_ROOT points at {chosen}, which does not exist — "
            "ignoring it and falling back to the repo-relative corpus. "
            "A stale value usually means the shell was started before the corpus moved, "
            "or the drive it names is not mounted.",
            RuntimeWarning,
            stacklevel=2,
        )
    for name in ("DATA AIC 2026", "DATA AIC 2025"):
        if (repo / name).is_dir():
            return (repo / name).resolve()
    return (repo / "DATA AIC 2025").resolve()


def resolve_extract_roots() -> list[Path]:
    """Every root holding per-video extract JSONL (ocr/captions/asr/objects).

    Ingest used to read a SINGLE hardcoded root (the hand-copied legacy subset,
    29-146 file/kenh). The full-corpus Colab pipeline output (873/873) lands in a
    SECOND root, ``results/kho-*``, that nothing scanned -- a rebuild silently
    regenerated a 3%-of-corpus index. This resolves BOTH so a caller can walk all
    of them; a later root in the returned list is the higher-priority one (kho-l21-l30
    is the sole, uniform-provenance full-corpus output; the legacy 29/146-file subset
    is an undated hand-copy with no script that reproduces it).

    Two kinds of root, lower-priority first:
      1. the legacy root: ``AIC_EXTRACT_ROOT`` env (the extract-output var -- distinct
         from ``AIC_DATA_DIR``/``AIC_DATA_ROOT``, which name the raw-corpus root) or
         ``<repo>/data/.extracted`` (falls back to the pre-rename ``.extracted-k01k02``
         with a warning if only that one exists on disk);
      2. every ``results/kho-*`` folder under each known raw-corpus data root
         (``resolve_data_dir()`` plus both known year folders) -- glob, not a
         hardcoded batch name, so a later batch (``kho-k01-k20``, ...) is picked up
         without a code change.

    Colab has no ``results/`` at all, so with nothing there this degrades to exactly
    the legacy root -- unchanged from the single-root behaviour this replaces.

    A ``results/kho-*`` candidate only counts if at least one of its
    ocr/captions/asr/objects subfolders holds a ``*.jsonl`` file -- guards a stray
    sibling (e.g. a ``kho-l21-l30.zip`` archive) or an empty placeholder directory
    from being mistaken for real content.

    Returns:
        Existing directories only (each satisfies ``.is_dir()``); empty if neither
        the legacy root nor any kho- folder exists on this machine.
    """
    repo = Path(__file__).resolve().parents[2]
    roots: list[Path] = []

    legacy_raw = os.environ.get("AIC_EXTRACT_ROOT")
    if legacy_raw:
        legacy = Path(legacy_raw).expanduser().resolve()
    else:
        new_default = (repo / "data" / ".extracted").resolve()
        old_default = (repo / "data" / ".extracted-k01k02").resolve()
        if not new_default.is_dir() and old_default.is_dir():
            warnings.warn(
                f"{new_default} does not exist but the pre-rename {old_default} does — "
                "using the old name. Rename data/.extracted-k01k02 to data/.extracted "
                "to clear this warning.",
                RuntimeWarning,
                stacklevel=2,
            )
            legacy = old_default
        else:
            legacy = new_default
    if legacy.is_dir():
        roots.append(legacy)

    channels = ("ocr", "captions", "asr", "objects")
    data_roots = (resolve_data_dir(), repo / "DATA AIC 2025", repo / "DATA AIC 2026")
    for data_root in data_roots:
        results_dir = data_root.resolve() / "results"
        if not results_dir.is_dir():
            continue
        for kho in sorted(results_dir.glob("kho-*")):
            kho = kho.resolve()
            if not kho.is_dir() or kho in roots:
                continue
            has_content = any(
                next((kho / ch).glob("*.jsonl"), None) is not None for ch in channels
            )
            if has_content:
                roots.append(kho)
    return roots


def resolve_query_root() -> Path:
    """Locate the BTC official query folder (``query-p{1,2,3}-groupA``, ``query_all``).

    It lived under the corpus root (``DATA AIC 2026/query``) until 2026-08-15, when the
    query files were re-filed under ``rule/query`` together with the other BTC-issued
    competition materials. Search order: the corpus root first (so an un-moved machine
    still works), then ``rule/query``. If neither exists, the corpus location is
    returned so a miss names the location callers have always used.
    """
    repo = Path(__file__).resolve().parents[2]
    candidates = [resolve_data_dir() / "query", repo / "rule" / "query"]
    for cand in candidates:
        if cand.is_dir():
            return cand
    return candidates[0]


def resolve_ref_subdir(name: str) -> Path:
    """Locate a non-corpus REFERENCE-bundle subfolder (LLandMark baseline, our OCR/ASR
    experiments, cross-checks) being relocated OUT of the raw-corpus root into a
    reference store.

    Search order: ``AIC_REF_DIR`` env → the old corpus root (``resolve_data_dir()``,
    where these used to sit). The first root whose ``<root>/name`` exists wins, so
    callers work both before and after the folders are moved; if none exists the
    preferred (first) root is returned so a miss names the intended location.

    Args:
        name: Reference subfolder, e.g. ``"2025 TEST BASELINE"`` or ``"chay demo"``.
    """
    roots: list[Path] = []
    env = os.environ.get("AIC_REF_DIR")
    if env:
        roots.append(Path(env).expanduser())
    roots.append(resolve_data_dir())
    for r in roots:
        cand = r / name
        if cand.exists():
            return cand
    return roots[0] / name


def list_video_ids(features_root: Path) -> list[str]:
    """List sorted video IDs from .npy CLIP feature file stems.

    Args:
        features_root: Directory containing per-video <video_id>.npy files.

    Returns:
        Sorted list of video IDs (file stems).

    Raises:
        FileNotFoundError: if features_root does not exist (fail-loud per Workflow #3).
    """
    if not features_root.exists():
        raise FileNotFoundError(
            f"CLIP features root not found: {features_root}. "
            "Check AIC_DATA_DIR or run hf_downloader.download_batch1_pre_computed."
        )
    ids = sorted(p.stem for p in features_root.glob("*.npy"))
    return ids
