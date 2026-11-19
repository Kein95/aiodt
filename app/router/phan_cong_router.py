"""Bảng phân công câu hỏi — đẩy đề, nhận câu, thả câu.

Trạng thái "đã có người nhận" phải nằm ở SERVER: đêm thi mỗi người một máy, tô màu ở trình
duyệt thì máy khác không thấy và hai người vẫn soi trùng một câu.
"""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.core.auth import find_user, require_auth
from app.service.phan_cong import bang_phan_cong

router = APIRouter(prefix="/phan-cong", tags=["phan-cong"])


class CauDeBai(BaseModel):
    qid: str = Field(min_length=1)
    # `task` quyết định HÌNH DẠNG hàng nộp: qa ra 3 cột, trake ra n cột, còn lại 2 cột. Một
    # giá trị ngoài danh sách (`vqa`, `"qa "`) rơi xuống nhánh mặc định — CSV 2 cột, mất cột
    # đáp án, mà bộ kiểm định dạng vẫn cho qua vì 2 cột là hợp lệ cho loại nó tưởng.
    task: Literal["kis", "vkis", "qa", "trake"] = "kis"
    text: str = ""


class DeBaiBody(BaseModel):
    items: list[CauDeBai] = Field(default_factory=list)


class QidBody(BaseModel):
    qid: str = Field(min_length=1)


class ChotBody(BaseModel):
    qid: str
    video_id: str = ""
    frame_idx: int | None = None
    answer: str = ""      # QA: đáp án chữ
    # TRAKE: một video, nhiều khung theo thứ tự mốc E1..En. Mốc chưa điền để None chứ không
    # bỏ đi — rơi một phần tử là mọi mốc sau nó lùi một bậc và bài nộp sai toàn bộ chuỗi.
    moc: list[int | None] = Field(default_factory=list)
    # Đường ảnh của khung đã chốt (`/api/v1/keyframe/<video>/<seq>`), do trình duyệt gửi kèm
    # khi chốt thẳng từ khu làm việc. Bảng dùng nó để hiện ảnh cho người điều phối soi chéo.
    anh: str = ""
    ghi_chu: str = ""


class NenCau(BaseModel):
    qid: str = Field(min_length=1)
    # Giữ nguyên dạng hits của run JSON (kis/vkis: video_id+frame_idx, qa: thêm answer,
    # trake: video_id+frames) để không phải dịch qua lại giữa hai cách mô tả một hàng nộp.
    hits: list[dict] = Field(default_factory=list)


class NenBody(BaseModel):
    items: list[NenCau] = Field(default_factory=list)


@router.put("/nen")
async def dat_nen(body: NenBody, _: dict = Depends(require_auth)) -> dict:
    """Nạp lớp nền do lượt chạy mẻ (AutoView) sinh ra.

    Không phải chốt, không chiếm nhãn của ai: nó chỉ đảm bảo câu KHÔNG ai kịp soi vẫn có
    hàng nộp thay vì rơi khỏi ``run.json`` và cầm chắc 0 điểm.
    """
    if not body.items:
        raise HTTPException(status_code=400, detail="Không có câu nào")
    return bang_phan_cong.dat_nen([it.model_dump() for it in body.items])


def _ten_cua(payload: dict) -> tuple[str, str]:
    u = payload.get("sub") or ""
    nguoi = find_user(u) or {}
    return u, (nguoi.get("name") or u)


@router.get("")
async def xem_bang(ai: dict = Depends(require_auth)) -> dict:
    """Toàn bộ bảng: đề + nhãn hiện tại. Trình duyệt hỏi lại vài giây một lần.

    Kèm ``toi``: mỗi người đã là một tài khoản riêng nên màu có ngay từ lúc đăng nhập, không
    đợi đến khi nhận câu đầu tiên — trình duyệt không tự suy ra được vì màu lấy theo VỊ TRÍ
    tài khoản trong ``users.json``.
    """
    u, ten = _ten_cua(ai)
    bang = bang_phan_cong.doc_bang()
    # Poll 4s/nhip x N nguoi: nen[qid].hits la pool me nen (toi 100 hit x N cau ~ 159KB) nhung
    # UI chi doc SO hang nen. Ship rong dung 1 con dem -> payload 159KB ve vai KB, bot chen vao
    # ong chung khi GPU dang ban. /run-json van doc doc_bang() day du server-side, khong qua day.
    bang["nen"] = {qid: {"n": len(v.get("hits") or []), "ts": v.get("ts")}
                   for qid, v in (bang.get("nen") or {}).items()}
    return {
        **bang,
        "toi": {"user": u, "ten": ten, "mau": bang_phan_cong.mau_cua(u)},
    }


@router.get("/run-json")
async def run_json(_: dict = Depends(require_auth)) -> list[dict]:
    """Chốt của cả nhóm → đúng dạng run JSON mà ``scripts/build_submission.py`` ăn vào.

    Một lần gọi là có bản tổng hợp mới nhất, không phải đi hỏi từng người::

        curl -H "Authorization: Bearer <token>" .../api/v1/phan-cong/run-json > run.json
        python scripts/build_submission.py --run run.json --out nop/ --zip

    KHÔNG tự sinh CSV ở đây: luật dòng nộp (chèn láng giềng, lọc keyframe trống, lấp ô trống
    TRAKE, cắt đáp án 100 ký tự, tên tệp theo tên truy vấn BTC) đã nằm trong build_submission
    và đã được đo. Viết lại lần hai là dựng một đường nộp thứ hai lệch với đường đã kiểm.

    ``file`` mang lại đúng tên tệp BTC phát ra — tên CSV sai là câu đó không được chấm mà vẫn
    tính một lượt nộp. ``query`` mang nội dung đề để build_submission đếm được số mốc TRAKE.
    """
    d = bang_phan_cong.doc_bang()
    ket_qua = d.get("ket_qua") or {}
    nen = d.get("nen") or {}
    ra: list[dict] = []
    for cau in d.get("de_bai") or []:
        task = (cau.get("task") or "kis").lower()
        kq_nhom = ket_qua.get(cau["qid"]) or {}   # {username: chốt} — mỗi người một chốt
        hits = _hop_chot_va_nen(task, list(kq_nhom.values()),
                                (nen.get(cau["qid"]) or {}).get("hits"))
        if not hits and not kq_nhom:
            continue  # không ai chốt, không nền -> không có gì để nộp
        # Có chốt mà chốt hỏng (quên điền video) thì VẪN để lại mục rỗng: nó thành CSV rỗng,
        # và CSV rỗng là thứ `count_empty_csvs` chặn bản nộp lại để hỏi. Bỏ đi im lặng là câu
        # biến mất mà không ai biết có người đã tưởng mình chốt xong.
        ra.append({
            "qid": cau["qid"], "task": task,
            "file": f"{cau['qid']}.txt", "query": cau.get("text") or "",
            "hits": hits,
        })
    return ra


def _hop_chot_va_nen(task: str, cac_kq: list[dict], nen_hits: list[dict] | None) -> list[dict]:
    """Chốt của CẢ NHÓM lên HÀNG TRƯỚC pool máy, theo THỨ TỰ THỜI ĐIỂM chốt.

    Người chốt trước lên hàng 1 — thêm chốt mới của người khác không xô hàng cũ của ai.
    Điểm là trung bình R-Score tốt nhất ở top-{1,5,20,50,100}, nên hàng dưới hàng đầu chỉ
    có cộng thêm: chốt của người thứ hai ở hàng 2 vẫn có giá trị, và pool máy xếp sau vẫn
    được giữ nguyên giá trị của lượt chạy mẻ.

    QA: MỌI hàng chốt mang đáp án của NGƯỜI CHỐT nó — hai người hai đáp án là hai hàng
    riêng. Pool nền được đóng DẤU đáp án của HÀNG 1: đáp án thuộc về CÂU chứ không thuộc
    về một khung, và trộn nhiều đáp án vào cùng một pool là tự bắn vào chân.
    """
    con_lai = list(nen_hits or [])
    dau: list[dict] = []
    for kq in sorted(cac_kq, key=lambda x: str(x.get("ts") or "")):
        if not (kq.get("video_id") or "").strip():
            continue  # chốt hỏng (quên điền video): vẫn nằm trên bảng để soi, không lên run
        video_id = kq["video_id"].strip()
        if task == "trake":
            dau.append({"video_id": video_id, "frames": list(kq.get("moc") or [])})
            trung = (video_id, tuple(kq.get("moc") or []))
            con_lai = [h for h in con_lai
                       if (h.get("video_id"), tuple(h.get("frames") or [])) != trung]
            continue
        dau.append({"video_id": video_id, "frame_idx": kq.get("frame_idx"),
                    "answer": (kq.get("answer") or "").strip()})
        con_lai = [
            h for h in con_lai
            if (h.get("video_id"), h.get("frame_idx")) != (video_id, kq.get("frame_idx"))
        ]
    if task == "qa" and dau:
        con_lai = [{**h, "answer": dau[0]["answer"]} for h in con_lai]
    return [*dau, *con_lai]


@router.put("/de-bai")
async def dat_de_bai(body: DeBaiBody, _: dict = Depends(require_auth)) -> dict:
    """Đẩy bộ đề lên bảng. Nhãn của câu vẫn còn trong đề được GIỮ NGUYÊN."""
    if not body.items:
        raise HTTPException(status_code=400, detail="Bộ đề rỗng")
    return bang_phan_cong.dat_de_bai([it.model_dump() for it in body.items])


@router.post("/don-bang")
async def don_bang(_: dict = Depends(require_auth)) -> dict:
    """Xoá nhãn + chốt + nền của mọi câu, giữ bộ đề. Trả về bảng đã dọn.

    KHÔNG giới hạn theo vai: tài khoản trong ``auth/users.json`` không mang vai nào, nên một
    phép kiểm ở đây chỉ là hình thức. Rào chắn thật nằm ở giao diện (hỏi lại xác nhận) và ở
    ``.bak.json`` mà ``don_bang`` chép trước khi xoá.
    """
    return bang_phan_cong.don_bang()


@router.post("/xoa-de-bai")
async def xoa_de_bai_end(_: dict = Depends(require_auth)) -> dict:
    """Xoá SẠCH bảng: cả bộ đề lẫn nhãn + chốt + nền. Rào chắn giống ``/don-bang``."""
    return bang_phan_cong.xoa_de_bai()


@router.post("/nhan")
async def nhan(body: QidBody, ai: dict = Depends(require_auth)) -> dict:
    """Nhận một câu. Người đến trước giữ câu; người sau nhận về đúng chủ hiện tại."""
    u, ten = _ten_cua(ai)
    duoc, nhan_hien_tai = bang_phan_cong.nhan_cau(body.qid, u, ten)
    # 409 chứ không 200: trình duyệt phải phân biệt "nhận được" với "người khác giữ mất rồi"
    # để hiện đúng màu, thay vì im lặng vẽ màu của mình lên câu của người khác.
    if not duoc:
        raise HTTPException(status_code=409,
                            detail={"loi": "Câu này đã có người nhận", "nhan": nhan_hien_tai})
    return {"qid": body.qid, "nhan": nhan_hien_tai}


@router.post("/chot")
async def chot(body: ChotBody, ai: dict = Depends(require_auth)) -> dict:
    """Chốt khung/đáp án cho một câu — kể cả câu NGƯỜI KHÁC đang giữ.

    Nhãn chỉ là chống soi trùng, không phải khoá: hai người cùng soi một câu thì CẢ HAI
    kết quả phải còn trên bảng (mỗi người một chốt, chốt lại thay thế của chính mình) để
    người điều phối tự chọn khi lấy run.json. Chặn người sau là mất công thật của một người.

    Đây là thứ người điều phối gọi lại để soi: ``GET /phan-cong`` trả về cả bộ đề, ai giữ
    câu nào, và các chốt — đủ để kiểm lại mà không phải đi hỏi từng người.
    """
    u, ten = _ten_cua(ai)
    if not body.video_id and body.frame_idx is None and not body.answer and not any(
        m is not None for m in body.moc
    ):
        raise HTTPException(status_code=400, detail="Chốt rỗng: cần video_id/frame_idx hoặc đáp án")
    bang_phan_cong.chot_cau(body.qid, u, ten, body.model_dump())
    return bang_phan_cong.doc_bang()


@router.post("/bo-chot")
async def bo_chot(body: QidBody, ai: dict = Depends(require_auth)) -> dict:
    u, _ten = _ten_cua(ai)
    if not bang_phan_cong.bo_chot(body.qid, u):
        raise HTTPException(status_code=403, detail="Chỉ người đã chốt mới gỡ được")
    return {"qid": body.qid, "ket_qua": None}


@router.post("/tha")
async def tha(body: QidBody, ai: dict = Depends(require_auth)) -> dict:
    u, _ten = _ten_cua(ai)
    # KHÔNG nhận cờ ép từ thân yêu cầu: `ep` bỏ qua phép kiểm chủ sở hữu, nên để client tự
    # khai là ai cũng gỡ được nhãn của người khác giữa đêm thi — đúng thứ bảng này sinh ra
    # để chặn. Muốn có quyền điều phối thì phải đến từ vai trong phiên, không phải từ JSON.
    if not bang_phan_cong.tha_cau(body.qid, u):
        raise HTTPException(status_code=403, detail="Chỉ người đang giữ câu mới thả được")
    return {"qid": body.qid, "nhan": None}
