"""Google Cloud Translation — endpoint on-demand, KHÔNG trên hot path.

Gated (mỗi call tốn quota key); chưa cấu hình key thì không bao giờ chạm mạng. Lỗi
upstream đã được dich_google nuốt về None nên endpoint luôn 200.

`/translate/soi` ("Soi bản dịch thứ hai") đã gỡ 31/08: nguồn LLM (9router) có lúc trả
lại chính tiếng Việt nên phép đối chiếu sập đúng lúc cần nó — một nguồn dịch duy nhất
(engine) và người soi tự đọc bản dịch đó còn đáng tin hơn.
"""
from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from app.core.auth import require_auth
from app.core.settings import get_settings
from app.service.translate.google_translate import dich_google

router = APIRouter()


class GtReply(BaseModel):
    gt: str | None = None


@router.get("/translate/gt")
async def translate_gt(
    text: str = Query(min_length=1, max_length=2000),
    _: None = Depends(require_auth),
) -> GtReply:
    key = get_settings().google_translate_api_key
    if not key:
        return GtReply(gt=None)
    # urlopen chặn — cùng bài của keyframe_router: đẩy sang threadpool khỏi event loop
    return GtReply(gt=await run_in_threadpool(dich_google, text, key))
