"""Hugging Face dataset download + zip-extract helper.

Production data source is YOUR_HF_USER/YOUR_DATA_REPO. Batch 1 (L21-L30) ships
4 pre-computed artifact zips; batch 2 (K01-K20) is raw mp4 only.

Per Workflow #3 finding: HF folder layout sometimes nests zips under a
"video batch 1/" prefix — caller must pass exact filename including prefix.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

_DATASET_REPO = "YOUR_HF_USER/YOUR_DATA_REPO"

# Batch 1 (L21-L30) pre-computed artifact filenames on HF.
_BATCH1_ARTIFACTS: dict[str, str] = {
    "clip_features": "video batch 1/clip-features-32-aic25-b1.zip",
    "map_keyframes": "video batch 1/map-keyframes-aic25-b1.zip",
    "media_info": "video batch 1/media-info-aic25-b1.zip",
    "objects": "video batch 1/objects-aic25-b1.zip",
}


def download_artifact(
    repo_id: str,
    filename: str,
    dest_dir: Path,
    token: str | None = None,
) -> Path:
    """Download a single file from an HF dataset repo.

    Args:
        repo_id: e.g. "YOUR_HF_USER/YOUR_DATA_REPO".
        filename: Path within the repo (may include subfolders).
        dest_dir: Local directory to place the downloaded file.
        token: Optional HF auth token (for private repos / rate-limit relief).

    Returns:
        Absolute Path to the downloaded file.
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    local = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        local_dir=str(dest_dir),
        token=token,
    )
    return Path(local).resolve()


def extract_zip(zip_path: Path, dest_dir: Path) -> Path:
    """Extract a zip into dest_dir.

    Args:
        zip_path: Path to .zip archive.
        dest_dir: Target extraction root.

    Returns:
        Path to dest_dir (caller should use find_artifact_root to locate
        the actual nested inner folder, since HF zips wrap with a prefix).
    """
    zip_path = Path(zip_path)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    if not zip_path.exists():
        raise FileNotFoundError(f"Zip not found: {zip_path}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)
    return dest_dir


def download_batch1_pre_computed(
    dest_dir: Path,
    token: str | None = None,
) -> dict[str, Path]:
    """Download all 4 batch-1 pre-computed zips (L21-L30) from the HF mirror.

    Returns:
        Dict mapping artifact name → local zip Path.
        Keys: "clip_features", "map_keyframes", "media_info", "objects".
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    for name, remote in _BATCH1_ARTIFACTS.items():
        out[name] = download_artifact(_DATASET_REPO, remote, dest_dir, token=token)
    return out
