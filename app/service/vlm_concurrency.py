"""Tran goi VLM dung chung CA TIEN TRINH, khong phai moi request mot tran.

Vi sao can: `vlm_max_concurrency` duoc chinh len 20 khi tinh cho MOT nguoi hoi. De thi
cho 5 tai khoan, tuc co the 5 nguoi hoi cung luc; moi request tu mo mot
`asyncio.Semaphore(20)` rieng thi GPU nhan 5 x 20 = 100 lenh song song trong khi KV chi
nam duoc chung 24 chuoi o do dai toi da. Qua tran, vLLM khong bao loi ma DUOI BOT chuoi
dang chay roi tinh lai prefill cua chung — voi anh thi prefill la khuc dat nhat, nen ta tra
tien hai lan cho cung mot khung.

Chia theo kich thuoc de mot phien chay le (test) khong an chung tran voi cau hinh that.
"""

import asyncio

_goi: dict[int, asyncio.Semaphore] = {}


def goi_vlm(n: int) -> asyncio.Semaphore:
    """Tra ve tran dung chung cho muc `n`. Mot nguoi hoi duoc ca `n` suat; nam nguoi chia nhau `n`."""
    if n not in _goi:
        _goi[n] = asyncio.Semaphore(n)
    return _goi[n]
