"""PE-Core visual encoder — text + image embeddings via OpenCLIP.

Produces 1280-dim float vectors aligned to the ``keyframes_pe_core`` Milvus
collection (PE-Core-bigG-14-448). Both modalities are L2-normalized because the
collection's metric is inner-product (IP), where ``cos(a, b) == a·b`` only when
both vectors are unit length.

Heavy deps (torch, open_clip) are imported lazily inside ``_ensure_loaded`` so
``python -c "import app.main"`` stays green on machines without the model stack,
and the multi-GB weight download happens on first call rather than at import.
"""
from __future__ import annotations

import threading

from app.core.logger import get_logger

log = get_logger(__name__)


class VisualEncoder:
    """Lazy-loaded OpenCLIP PE-Core encoder for queries and keyframes.

    The model, tokenizer, and preprocess transform are constructed once on the
    first encode call and cached on the instance for the process lifetime.
    """

    def __init__(self, settings) -> None:
        self._settings = settings
        self._model = None
        self._tokenizer = None
        self._preprocess = None
        self._device = None
        # Serializes lazy load + forward. The encoder is a shared singleton across
        # concurrent requests; two threads loading the multi-GB weights at once, or
        # two CPU torch forwards in parallel, crash the native runtime (SIGSEGV).
        self._lock = threading.Lock()

    def _ensure_loaded(self) -> None:
        """Build + cache model/tokenizer/preprocess on first use (idempotent)."""
        if self._model is not None:
            return

        import torch  # noqa: PLC0415 — lazy heavy import (see module docstring)
        import open_clip  # noqa: PLC0415

        model_id = self._settings.visual_encoder_model
        device = "cuda" if torch.cuda.is_available() else "cpu"

        # create_model_and_transforms returns (model, preprocess_train, preprocess_val);
        # only the inference transform is needed for encoding. The pretrained tag is
        # REQUIRED — PE-Core-bigG-14-448 ships its weights under the 'meta' tag in
        # open_clip; omitting it loads random weights.
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_id, pretrained=self._settings.visual_encoder_pretrained
        )
        tokenizer = open_clip.get_tokenizer(model_id)

        model.eval()
        model.to(device)

        self._model = model
        self._tokenizer = tokenizer
        self._preprocess = preprocess
        self._device = device
        log.info("visual_encoder.loaded", model=model_id, device=device, dim=self._settings.visual_encoder_dim)

    def encode_text(self, text: str) -> list[float]:
        """Embed a single text query → L2-normalized 1280-dim vector."""
        return self.encode_texts([text])[0]

    def encode_texts(self, texts: list[str]) -> list[list[float]]:
        """Batch-embed text queries → list of L2-normalized 1280-dim vectors."""
        import torch  # noqa: PLC0415

        with self._lock:
            self._ensure_loaded()
            self._canh_bao_neu_bi_cat(texts)
            with torch.no_grad():
                tokens = self._tokenizer(texts).to(self._device)
                feats = self._model.encode_text(tokens)
                feats = feats / feats.norm(dim=-1, keepdim=True)
                return feats.cpu().tolist()

    def _canh_bao_neu_bi_cat(self, texts: list[str]) -> None:
        """Ghi log khi mot truy van dai hon context_length — open_clip cat cut IM LANG.

        Nut that duy nhat moi chu di qua truoc khi thanh vector, nen mot phep kiem o day
        phu het: cau ghim, cau tu cau dich song, va ca `visual_en` neu kenh do duoc bat.
        Khong cat, khong sua, khong nem — chi lam cho su viec NHIN THAY DUOC. Cat cut la
        quyet dinh cua nguoi viet truy van, khong phai cua ham nay.

        Vi sao khong du neu chi chan o loi nhac: `FAITHFUL_EN_PROMPT` chan theo 55 TU con
        bo ma hoa chan theo 72 TOKEN, va ti le tu->token khong co dinh. Do 20/08 tren bed
        groupA: mot cau 53 tu ra 95 token (ti le 1,79 thay vi ~1,27 ma chu thich gia dinh)
        vi no chua so va mot chuoi chu tren man hinh trong ngoac kep — BPE be nho nhung
        thu do. Mat 25 token cuoi, trong do co dung chuoi 'COVID-19' ma quy tac 5 bao phai
        giu bang moi gia. Loi nhac khong the tu dem BPE, nen phep kiem phai o day.
        """
        ctx = getattr(self._tokenizer, "context_length", None)
        if not ctx:
            return
        for text in texts:
            n = len(self._tokenizer.encode(text))
            if n > ctx - 2:  # 2 o danh cho SOT/EOT
                log.warning(
                    "visual_encoder.truy_van_bi_cat_cut",
                    so_token=n, tran=ctx - 2, mat=n - (ctx - 2),
                    duoi=text[-60:],
                )

    def encode_image(self, image) -> list[float]:
        """Embed one PIL.Image keyframe → L2-normalized 1280-dim vector."""
        import torch  # noqa: PLC0415

        with self._lock:
            self._ensure_loaded()
            with torch.no_grad():
                # preprocess yields a CHW tensor; unsqueeze to a 1-image batch.
                tensor = self._preprocess(image).unsqueeze(0).to(self._device)
                feats = self._model.encode_image(tensor)
                feats = feats / feats.norm(dim=-1, keepdim=True)
                return feats[0].cpu().tolist()
