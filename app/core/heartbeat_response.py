"""Giữ kết nối sống qua trần 100s của Cloudflare bằng cách nhỏ giọt khoảng trắng.

VÌ SAO CÓ TỆP NÀY

Lỗi 524 của Cloudflare bắn khi origin **chưa gửi byte nào** của phản hồi trong 100 giây —
đó là đồng hồ *byte đầu tiên*, không phải đồng hồ tổng thời gian. Mọi endpoint của ta ôm
trọn kết quả rồi mới bắn một cục JSON, nên suốt lúc làm việc proxy nhìn thấy một kết nối
câm và kết luận origin đã chết.

Hậu quả đo được 19/08: engine ghi **200 OK** trong log của chính nó cho đúng những request
mà client nhận 520/524 — tức câu trả lời đã làm xong rồi chết trên đường về. Ta trả trọn
tiền GPU rồi vứt kết quả, và `score_gt` thử lại 3 lần nên trả tiền ba lượt. Lượt đo 211 câu
qua tunnel từng chết 147/211 vì đúng cơ chế này (xem `scripts/chay_e2e_boot.py:14`).

CÁCH LÀM

JSON cho phép khoảng trắng đứng trước giá trị, nên nhỏ giọt `b" "` trong lúc chờ là hợp lệ
với mọi bộ phân tích — `requests.Response.json()` nuốt bình thường. **Client không phải sửa
một dòng nào.**

CÁI GIÁ, PHẢI BIẾT TRƯỚC

Gửi byte đầu tiên là chốt cứng mã trạng thái 200. Sau đó hỏng thì không trả 500 được nữa,
lỗi phải đi trong thân JSON (khoá ``error``). Vì thế `AN_TOAN_GIAY` tồn tại: trong khoảng
đó ta CHƯA gửi gì, nên một lỗi nhanh — gần như mọi lỗi thật — vẫn đi đường ngoại lệ bình
thường và vẫn ra 500 đúng nghĩa. Chỉ những lượt đã chạy quá lâu mới chuyển sang nhỏ giọt,
và một lượt chạy quá lâu thì thà nhận thân báo lỗi còn hơn nhận 524 không nội dung.
"""
from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable
from typing import Any

from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from app.core.logger import get_logger

log = get_logger(__name__)

# Chưa gửi gì trong ngần này giây: đủ để gần như mọi lượt bình thường (KIS ~9s) và mọi lỗi
# nhanh đi trọn đường cũ, giữ nguyên mã trạng thái thật. Chỉ lượt vượt mốc mới nhỏ giọt.
AN_TOAN_GIAY = 15.0

# Nhịp nhỏ giọt sau đó. Rộng rãi dưới trần 100s để dao động mạng không ăn mất nhịp nào.
NHIP_GIAY = 15.0


def _than_json(gia_tri: Any) -> bytes:
    if isinstance(gia_tri, BaseModel):
        return gia_tri.model_dump_json().encode()
    return json.dumps(gia_tri, ensure_ascii=False, default=str).encode()


async def nho_giot_json(cong_viec: Awaitable[Any], *, ten: str = "") -> Any:
    """Chạy ``cong_viec``; trả JSONResponse nếu nhanh, StreamingResponse nếu chậm.

    Nhanh (< ``AN_TOAN_GIAY``): chưa gửi byte nào, nên ngoại lệ được ném ra ngoài cho
    FastAPI xử lý như cũ — mã trạng thái, handler lỗi, mọi thứ giữ nguyên.

    Chậm: gửi khoảng trắng mỗi ``NHIP_GIAY`` để đồng hồ 524 không bao giờ khởi động, rồi
    gửi thân thật. Hỏng ở giai đoạn này thì thân là ``{"error": ..., "hits": [], ...}``
    với mã 200 — không còn cách nào khác, byte đầu đã đi rồi.
    """
    task = asyncio.ensure_future(cong_viec)
    try:
        # shield: hết giờ ở ĐÂY chỉ có nghĩa "chưa xong", không được huỷ công việc.
        ket_qua = await asyncio.wait_for(asyncio.shield(task), timeout=AN_TOAN_GIAY)
        return JSONResponse(content=json.loads(_than_json(ket_qua)))
    except asyncio.TimeoutError:
        pass  # chậm → chuyển sang nhỏ giọt

    log.info("nho_giot.bat_dau", ten=ten, sau_giay=AN_TOAN_GIAY)

    async def than() -> AsyncIterator[bytes]:
        # `asyncio.wait` chu khong phai `wait_for`: `wait_for` NEM LAI ngoai le cua task,
        # va ngoai le do khong phai TimeoutError nen no thoat khoi generator truoc khi toi
        # nhanh bao loi ben duoi — than rong, client nhan JSON hong. `wait` chi bao "xong
        # hay chua", khong bao gio lam vong lap no.
        while True:
            xong, _ = await asyncio.wait({task}, timeout=NHIP_GIAY)
            if xong:
                break
            yield b" "
        try:
            yield _than_json(task.result())
        except Exception as exc:  # noqa: BLE001 — 200 da chot, loi phai di trong than
            log.warning("nho_giot.hong_sau_khi_da_gui", ten=ten, error=str(exc))
            yield json.dumps(
                {"error": f"{type(exc).__name__}: {exc}", "hits": [], "total": 0,
                 "took_ms": None},
                ensure_ascii=False,
            ).encode()

    return StreamingResponse(than(), media_type="application/json")
