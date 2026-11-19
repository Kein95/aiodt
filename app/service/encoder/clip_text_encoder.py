"""CLIP-B/32 text tower — local query encoder for the no-Docker demo path.

Drop-in for :class:`VisualEncoder.encode_text` when the running box can't host the
PE-Core stack (open_clip absent, multi-GB weights). Encodes a query into the SAME
512-dim CLIP-B/32 space as the BTC-provided keyframe features, so cosine search
over those features is meaningful. Uses ``transformers`` (already installed) — the
version-stable ``text_model`` + ``text_projection`` path, safetensors weights.

Heavy imports (torch, transformers) are lazy so module import stays light; the
~600 MB CLIP weights download on first encode, then cache on the instance.
"""
from __future__ import annotations

from app.core.logger import get_logger

log = get_logger(__name__)

_CLIP_NAME = "openai/clip-vit-base-patch32"


class ClipTextEncoder:
    """Lazy CLIP-B/32 text encoder → L2-normalized 512-dim list[float]."""

    def __init__(self, settings) -> None:
        self._settings = settings
        self._tok = None
        self._clip = None
        self._img_proc = None

    def _ensure_loaded(self) -> None:
        if self._clip is not None:
            return
        from transformers import CLIPModel, CLIPTokenizer  # noqa: PLC0415 — lazy heavy import

        self._tok = CLIPTokenizer.from_pretrained(_CLIP_NAME)
        self._clip = CLIPModel.from_pretrained(_CLIP_NAME, use_safetensors=True)
        self._clip.train(False)
        log.info("clip_text_encoder.loaded", model=_CLIP_NAME, dim=512)

    def encode_image(self, image) -> list[float]:
        """Embed one PIL.Image → L2-normalized 512-dim vector (same space as docs/text).

        Lets the VKIS clip aggregator reuse this encoder: query-clip frames land in the
        same CLIP-B/32 space as the BTC keyframe features the index is built on.
        """
        self._ensure_loaded()
        import torch  # noqa: PLC0415

        if self._img_proc is None:
            from transformers import CLIPImageProcessor  # noqa: PLC0415

            self._img_proc = CLIPImageProcessor.from_pretrained(_CLIP_NAME)
        with torch.no_grad():
            inputs = self._img_proc(images=image, return_tensors="pt")
            vec = self._clip.get_image_features(pixel_values=inputs["pixel_values"])
            vec = torch.nn.functional.normalize(vec.float(), dim=-1)
            return vec[0].tolist()

    def encode_text(self, text: str) -> list[float]:
        """Embed one query → L2-normalized 512-dim vector (plain list for the searcher)."""
        self._ensure_loaded()
        import torch  # noqa: PLC0415

        with torch.no_grad():
            inp = self._tok(
                [text], padding=True, truncation=True, max_length=77, return_tensors="pt"
            )
            out = self._clip.text_model(**inp)
            vec = self._clip.text_projection(out.pooler_output)
            vec = torch.nn.functional.normalize(vec.float(), dim=-1)
            return vec[0].tolist()

    def encode_texts(self, texts: list[str]) -> list[list[float]]:
        return [self.encode_text(t) for t in texts]
