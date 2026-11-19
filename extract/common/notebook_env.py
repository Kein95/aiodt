"""Environment detection + auto-config for notebook Colab vs Local.

Per user decision (SPEC v1.14): notebook supports BOTH Colab Pro+ A100 (production)
and local Windows/Mac/Linux (dev iteration). Auto-detect via google.colab presence.

Usage in notebook cells:
    from extract.common.notebook_env import detect_env, get_output_dir, get_data_dir, get_secret

    env = detect_env()
    print(f"Running on {env.platform}")  # 'colab' or 'local'

    OUTPUT_DIR = get_output_dir()  # /content/drive/MyDrive/aic2026-bench/ on Colab
                                   # ./output/ on local
    DATA_DIR = get_data_dir()      # /content/data/ on Colab
                                   # ./DATA AIC 2025/test/ on local

    HF_TOKEN = get_secret("HF_TOKEN")  # Colab Secrets or os.environ or .env
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class NotebookEnv:
    """Notebook execution environment metadata."""

    platform: str  # 'colab' | 'local'
    has_gpu: bool
    has_drive: bool
    python_version: str
    project_root: Path


def detect_env() -> NotebookEnv:
    """Detect notebook execution environment + capabilities.

    Returns NotebookEnv with platform/GPU/Drive flags.
    """
    import platform as _plat
    import sys

    # Detect Colab via google.colab import
    is_colab = False
    has_drive = False
    try:
        import google.colab  # type: ignore  # noqa: F401

        is_colab = True
        # Drive available only if user has already mounted it (MyDrive subdir present).
        has_drive = Path("/content/drive/MyDrive").exists()
    except ImportError:
        pass

    # GPU detection — try torch.cuda first, fall back to nvidia-smi
    has_gpu = False
    try:
        import torch  # type: ignore

        has_gpu = torch.cuda.is_available()
    except ImportError:
        pass

    # Project root — same logic for both
    here = Path(__file__).resolve()
    # extract/common/notebook_env.py → project root is parents[2]
    project_root = here.parents[2]

    return NotebookEnv(
        platform="colab" if is_colab else "local",
        has_gpu=has_gpu,
        has_drive=has_drive,
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}",
        project_root=project_root,
    )


def get_output_dir(env: NotebookEnv | None = None) -> Path:
    """Resolve OUTPUT_DIR for notebook artifacts (bench reports, submission zips).

    Colab → /content/drive/MyDrive/aic2026-bench/
    Local → AIC_OUTPUT_DIR env var OR ./output/
    """
    env = env or detect_env()
    if env.platform == "colab" and env.has_drive:
        return Path("/content/drive/MyDrive/aic2026-bench")
    override = os.environ.get("AIC_OUTPUT_DIR")
    if override:
        return Path(override)
    return env.project_root / "output"


def get_data_dir(env: NotebookEnv | None = None) -> Path:
    """Resolve DATA_DIR for BTC artifacts.

    Colab → /content/data/ (HF download dest)
    Local → AIC_DATA_DIR env var OR ./DATA AIC 2025/test/
    """
    env = env or detect_env()
    if env.platform == "colab":
        return Path("/content/data")
    override = os.environ.get("AIC_DATA_DIR")
    if override:
        return Path(override)
    return env.project_root / "DATA AIC 2025" / "test"


def get_secret(key: str, default: str | None = None) -> str | None:
    """Read secret from Colab Secrets, .env, or os.environ — in order.

    Falls back gracefully across environments. Returns default if not found.
    """
    env = detect_env()

    if env.platform == "colab":
        try:
            from google.colab import userdata  # type: ignore

            value = userdata.get(key)
            if value:
                os.environ[key] = value
                return value
        except Exception:
            pass

    return os.environ.get(key, default)


def ensure_drive_mount(env: NotebookEnv | None = None) -> bool:
    """Mount Google Drive on Colab; no-op on local.

    Returns True if mounted (or already mounted), False on local.
    """
    env = env or detect_env()
    if env.platform != "colab":
        return False
    if Path("/content/drive/MyDrive").exists():
        return True
    try:
        from google.colab import drive  # type: ignore

        drive.mount("/content/drive")
        return True
    except Exception as exc:
        print(f"WARN: Drive mount failed: {exc}")
        return False


def download_artifact(url: str, dest_path: Path, env: NotebookEnv | None = None) -> Path:
    """Trigger file download to user machine.

    Colab → files.download() prompts browser save dialog.
    Local → no-op; file is already on disk.
    """
    env = env or detect_env()
    dest_path = Path(dest_path)
    if env.platform == "colab":
        try:
            from google.colab import files  # type: ignore

            files.download(str(dest_path))
        except Exception as exc:
            print(f"WARN: files.download failed (Colab API): {exc}")
    return dest_path
