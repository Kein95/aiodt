"""PhoWhisper-large Vietnamese ASR worker.

Pipeline:
    1. ffmpeg extracts audio → 16 kHz mono wav (temp file).
    2. HF transformers pipeline("automatic-speech-recognition",
       model="vinai/PhoWhisper-large", return_timestamps=True,
       chunk_length_s=30) runs the transcription.
    3. Output is written as a single-line JSONL record:
       {video_id, full_text, segments: [{start, end, text}]}.

Idempotent: re-run is skipped when output_jsonl already exists.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

# Process-wide ASR pipeline cache: PhoWhisper-large is ~3 GB — load once
# per session, keyed by (model_name, batch_size).
_ASR_CACHE: dict[tuple[str, int], object] = {}


def _get_asr_pipeline(model_name: str, batch_size: int):
    """Load + cache the HF ASR pipeline."""
    key = (model_name, batch_size)
    if key not in _ASR_CACHE:
        import torch  # noqa: PLC0415 — local heavy import
        from transformers import pipeline  # type: ignore

        # device=0 → first CUDA GPU, -1 → CPU. Without it transformers defaults to
        # CPU even on a GPU box, making Whisper-large ASR ~10× slower.
        device = 0 if torch.cuda.is_available() else -1
        _ASR_CACHE[key] = pipeline(
            "automatic-speech-recognition",
            model=model_name,
            chunk_length_s=30,
            return_timestamps=True,
            batch_size=batch_size,
            device=device,
        )
    return _ASR_CACHE[key]


def _extract_audio_to_wav(video_path: Path, wav_path: Path) -> None:
    """Run ffmpeg to dump 16 kHz mono PCM wav."""
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-vn",
        str(wav_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed for {video_path}: {proc.stderr.strip()}"
        )


def transcribe(
    video_path: Path,
    output_jsonl: Path,
    model_name: str = "vinai/PhoWhisper-large",
    batch_size: int = 8,
) -> dict:
    """Transcribe a video with PhoWhisper-large.

    Args:
        video_path: Path to input mp4.
        output_jsonl: Path to write single-line JSONL record.
        model_name: HF model id (override for smaller variants in dev).
        batch_size: ASR pipeline batch size.

    Returns:
        dict with keys: video_id, n_segments, full_text_len.

    Raises:
        ImportError: transformers / torch missing.
        FileNotFoundError: video_path missing.
        RuntimeError: ffmpeg failure.
    """
    video_path = Path(video_path)
    output_jsonl = Path(output_jsonl)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    if output_jsonl.exists():
        with output_jsonl.open("r", encoding="utf-8") as f:
            rec = json.loads(f.readline() or "{}")
        return {
            "video_id": rec.get("video_id", video_path.stem),
            "n_segments": len(rec.get("segments", [])),
            "full_text_len": len(rec.get("full_text", "")),
        }

    try:
        asr = _get_asr_pipeline(model_name, batch_size)
    except ImportError as e:
        raise ImportError(
            "transformers not installed. Install: pip install transformers torch"
        ) from e

    video_id = video_path.stem
    with tempfile.TemporaryDirectory() as td:
        wav_path = Path(td) / f"{video_id}.wav"
        _extract_audio_to_wav(video_path, wav_path)
        result = asr(str(wav_path))

    chunks = result.get("chunks") or []
    segments = []
    for ch in chunks:
        ts = ch.get("timestamp") or (None, None)
        start = ts[0] if ts[0] is not None else 0.0
        end = ts[1] if ts[1] is not None else 0.0
        segments.append(
            {"start": float(start), "end": float(end), "text": ch.get("text", "")}
        )
    full_text = result.get("text", "") or " ".join(s["text"] for s in segments)

    rec = {"video_id": video_id, "full_text": full_text, "segments": segments}
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "video_id": video_id,
        "n_segments": len(segments),
        "full_text_len": len(full_text),
    }
