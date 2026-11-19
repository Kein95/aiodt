"""Gương tiến độ batch /auto phía server — để đọc tiến độ từ NGOÀI tab trình duyệt.

Batch chạy trong tab người vận hành; trước đây server không bắt sự kiện nào nên
người ngoài (Co-Pilot, API script) không biết batch tới câu mấy. Tab POST từng sự
kiện nhỏ qua ``POST /auto/progress``; bất kỳ ai đăng nhập đều ``GET /auto/progress``
để thấy n/total, ok/lỗi, độ trễ trung bình.

In-memory, không persist: restart serve là mất — vai trò của nó là canh một lượt
chạy, không phải lưu kết quả (kết quả thật vẫn là file đóng gói trong tab).
"""
from __future__ import annotations

import time
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter(prefix="/auto", tags=["auto"])

_TIEN_DO: dict[str, Any] = {
    "chay": False,
    "tong": 0,
    "bat_dau": None,
    "cap_nhat": None,
    "cau": {},
}


class SuKien(BaseModel):
    event: str  # "start" | "query" | "done"
    total: Optional[int] = None
    qid: Optional[str] = None
    task: Optional[str] = None
    ok: Optional[bool] = None
    took_ms: Optional[float] = None
    error: Optional[str] = None


def _tom_tat() -> dict:
    cau = _TIEN_DO["cau"]
    ok = sum(1 for v in cau.values() if v.get("ok"))
    loi = sum(1 for v in cau.values() if v.get("ok") is False)
    took = [v["took_ms"] for v in cau.values() if v.get("took_ms") is not None]
    return {
        "chay": _TIEN_DO["chay"],
        "tong": _TIEN_DO["tong"],
        "xong": ok + loi,
        "ok": ok,
        "loi": loi,
        "took_ms_tb": round(sum(took) / len(took)) if took else None,
        "bat_dau": _TIEN_DO["bat_dau"],
        "cap_nhat": _TIEN_DO["cap_nhat"],
        "cau": cau,
    }


@router.post("/progress")
async def post_progress(sk: SuKien) -> dict:
    now = time.time()
    if sk.event == "start":
        _TIEN_DO.update(chay=True, tong=int(sk.total or 0), bat_dau=now, cap_nhat=now, cau={})
    elif sk.event == "query":
        if not sk.qid:
            raise HTTPException(status_code=400, detail="event 'query' cần qid")
        _TIEN_DO["cau"][sk.qid] = {
            "task": sk.task,
            "ok": sk.ok,
            "took_ms": sk.took_ms,
            "error": (sk.error or "")[:200],
        }
        _TIEN_DO["cap_nhat"] = now
    elif sk.event == "done":
        _TIEN_DO["chay"] = False
        _TIEN_DO["cap_nhat"] = now
    else:
        raise HTTPException(status_code=400, detail="event phải là start|query|done")
    return _tom_tat()


@router.get("/progress")
async def get_progress() -> dict:
    return _tom_tat()
