"""Thu nho anh JPEG truoc khi gui VLM — giam token thi giac o phia prefill.

Duong VQA/rerank gui anh goc 1280x720 base64 thang, khong resize (xem
``app/factory/llm_factory.py::_b64_data_url`` va ``app/service/rerank/pointwise.py``).
Top-30 ung vien ~= 45k token thi giac (~1.500 token/anh). Ha canh dai xuong 448px
cat con ~190 token/anh — don bay lon nhat con lai vi prefill chiem ~94% mot luot.

Mac dinh TAT (``canh_dai_toi_da <= 0``): tra ve dung bytes goc, khong encode lai —
encode lai anh vua nho vua mat chat vo co, la thu tu do can tranh khi co khong dat.
"""
from __future__ import annotations

import io

from PIL import Image, UnidentifiedImageError

from app.core.logger import get_logger

log = get_logger(__name__)


def thu_nho_jpeg(anh: bytes, canh_dai_toi_da: int) -> bytes:
    """Tra ve JPEG voi canh dai <= ``canh_dai_toi_da``, giu ti le khung hinh.

    ``canh_dai_toi_da <= 0`` hoac anh da nho hon nguong -> tra ve ``anh`` nguyen ven
    (khong encode lai). Loi giai ma anh (bytes hong/khong phai anh) -> tra ve ``anh``
    nguyen ven va log warning; day la toi uu toc do, mot anh hong khong duoc lam chet
    mot truy van.
    """
    if canh_dai_toi_da <= 0:
        return anh
    try:
        with Image.open(io.BytesIO(anh)) as im:
            if max(im.size) <= canh_dai_toi_da:
                return anh
            # draft() xin libjpeg giai nen DCT-scaled (1/2, 1/4, 1/8) truoc khi resize,
            # re hon ~4 lan so voi giai nen full-res roi thu nho — xem
            # keyframe_router.py:_thumbnail_jpeg cho cung ky thuat nay.
            im.draft("RGB", (canh_dai_toi_da, canh_dai_toi_da))
            im.thumbnail((canh_dai_toi_da, canh_dai_toi_da), Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            im.convert("RGB").save(buf, "JPEG", quality=78)
            return buf.getvalue()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        log.warning("thu_nho_jpeg_failed", error=str(exc), n_bytes=len(anh))
        return anh
