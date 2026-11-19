"""Query history + evaluation endpoints.

The frontend logs each search with its client-measured round-trip latency,
lists recent queries, and marks each pass/fail (đạt / không đạt). Backed by a
plain JSONL file (app.service.history.query_log) — no DB, survives restarts.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.core.auth import require_auth
from app.service.history import ma_cau, nhat_ky_dang_nhap, query_log
from app.service.phan_cong.bang_phan_cong import mau_cua

router = APIRouter(prefix="/history", tags=["history"])


class LogEntry(BaseModel):
    task: str  # kis | vkis | qa | trake
    query: str
    latency_ms: float | None = None  # round-trip measured by the client
    n_results: int | None = None
    top: str | None = None  # top hit summary, e.g. "L24_V026 #11780"
    ts: str | None = None  # client ISO timestamp; server fills if absent
    qid: str | None = None  # "query-p1-19-qa"; server suy tu noi dung neu client bo trong


class RateBody(BaseModel):
    id: int
    verdict: str | None = None  # "pass" | "fail" | null (clears the mark)
    # Dong ma nguoi danh gia cho la DUNG, dang "L30_V072,459" hoac "L30_V072,459,xã giang ly".
    # Cham "dat" ma khong ghi lai dat o dau thi lan doi chieu sau khong con gi de doi chieu.
    chosen: str | None = None


@router.post("/log")
async def log(entry: LogEntry, who: dict = Depends(require_auth)) -> dict:
    rec = entry.model_dump()
    # Ai chay truy van nay. Lay tu token chu khong nhan tu than request: mot truong client
    # tu khai thi ai cung ghi duoc gi cung duoc, va so lieu doi chieu mat y nghia.
    rec["user"] = who.get("sub")
    rec["qid"] = rec.get("qid") or ma_cau.doan_ma_cau(entry.query)
    rec = query_log.log_query(rec)
    return {"id": rec["id"], "ts": rec.get("ts"), "qid": rec.get("qid")}


@router.get("")
async def list_history(limit: int = 200) -> dict:
    return {"entries": query_log.recent(limit)}


@router.get("/thong-ke")
async def thong_ke(limit: int = 1000, _: dict = Depends(require_auth)) -> dict:
    """Ai đăng nhập lúc nào, và mỗi người đã tra soát những mã câu nào.

    Gộp hai nguồn vì một mình không đủ: nhật ký đăng nhập biết ai vào lúc nào nhưng không
    biết họ làm gì; nhật ký truy vấn biết ai tra câu nào nhưng người chỉ đăng nhập rồi ngồi
    xem sẽ không xuất hiện ở đâu cả.
    """
    dang_nhap = nhat_ky_dang_nhap.gan_day(limit)
    truy_van = query_log.recent(limit)

    theo_nguoi: dict[str, dict] = {}

    def _o(u: str) -> dict:
        return theo_nguoi.setdefault(u, {
            # Cùng màu với bảng phân công, kể cả khi người đó chưa nhận câu nào.
            "user": u, "ten": u, "mau": mau_cua(u), "lan_dang_nhap": 0, "dang_nhap_gan_nhat": None,
            "dang_nhap_hong": 0, "so_truy_van": 0, "ma_cau": [], "cham_dat": 0, "cham_khong": 0,
            # Việc đang làm: cả nhóm ngồi khác nơi nên "ai đang ở câu nào, lúc nào" là thứ
            # duy nhất thay được cái nhìn quanh phòng.
            "dang_lam": None,
        })

    for r in dang_nhap:
        u = r.get("user") or "?"
        o = _o(u)
        if r.get("ok"):
            o["lan_dang_nhap"] += 1
            o["ten"] = r.get("ten") or o["ten"]
            # `gan_day` trả mới-nhất-trước, nên bản ghi ĐẦU tiên gặp đã là gần nhất.
            if o["dang_nhap_gan_nhat"] is None:
                o["dang_nhap_gan_nhat"] = r.get("ts")
        else:
            o["dang_nhap_hong"] += 1

    for r in truy_van:
        u = r.get("user") or "?"
        o = _o(u)
        o["so_truy_van"] += 1
        # `recent` trả mới-nhất-trước, nên bản ghi ĐẦU tiên của mỗi người là việc đang làm.
        if o["dang_lam"] is None:
            o["dang_lam"] = {"ts": r.get("ts"), "qid": r.get("qid"),
                             "task": r.get("task"), "query": r.get("query")}
        q = r.get("qid")
        if q and q not in o["ma_cau"]:
            o["ma_cau"].append(q)
        if r.get("verdict") == "pass":
            o["cham_dat"] += 1
        elif r.get("verdict") == "fail":
            o["cham_khong"] += 1

    for o in theo_nguoi.values():
        o["ma_cau"].sort()

    return {
        "nguoi": sorted(theo_nguoi.values(), key=lambda x: -x["so_truy_van"]),
        "dang_nhap_gan_day": dang_nhap[:50],
    }


@router.post("/rate")
async def rate(body: RateBody, who: dict = Depends(require_auth)) -> dict:
    return {"ok": query_log.rate(body.id, body.verdict, body.chosen, who.get("sub"))}


@router.delete("")
async def clear() -> dict:
    query_log.clear()
    return {"ok": True}
