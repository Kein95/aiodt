"""Vietnamese text embeddings via sentence-transformers.

Wraps the configured VN encoder model (default: BAAI/bge-m3, the Phase-0 winner).
The heavy sentence_transformers / torch deps are imported lazily on first use so
`python -c "import app.main"` stays green in environments without them. Embeddings
are L2-normalized at encode time so an inner-product (IP) Milvus metric behaves as
cosine similarity. Output dim is model-defined (bge-m3 = 1024).
"""
from __future__ import annotations

from app.core.logger import get_logger

log = get_logger(__name__)


class VnTextEncoder:
    """Lazy-loaded Vietnamese sentence-embedding encoder."""

    def __init__(self, settings) -> None:
        self._settings = settings
        self._model = None

    def _ensure_loaded(self) -> None:
        """Lazily import sentence_transformers and load the model onto cuda if available."""
        if self._model is not None:
            return

        # Heavy deps imported here (never at module top) to keep app import light.
        import torch
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model_name = self._settings.vn_encoder_model
        log.info("vn_text_encoder.loading", model=model_name, device=device)
        self._model = SentenceTransformer(model_name, device=device)
        log.info("vn_text_encoder.loaded", model=model_name, device=device)

    def encode(self, text: str) -> list[float]:
        """Encode a single string into a normalized embedding vector."""
        self._ensure_loaded()
        vec = self._model.encode(text, normalize_embeddings=True)
        return [float(x) for x in vec]

    def encode_batch(self, texts: list[str]) -> list[list[float]]:
        """Encode a batch of strings into a list of normalized embedding vectors."""
        self._ensure_loaded()
        if not texts:
            return []
        mat = self._model.encode(texts, normalize_embeddings=True)
        return [[float(x) for x in row] for row in mat]
