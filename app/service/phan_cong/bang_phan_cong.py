"""Bảng phân công câu hỏi — ai đang nhận câu nào, để hai người không soi trùng một câu.

Đêm thi mỗi người ngồi một máy, nên "đã có người nhận" phải là trạng thái CHUNG trên server;
tô màu ở phía trình duyệt thì máy khác không thấy, và hai người vẫn làm trùng.

Một tệp JSON dưới ``<repo>/data/`` khoá bằng lock trong tiến trình — cùng kiểu với
``query_log`` bên cạnh, và cùng ràng buộc: CHỈ ĐÚNG khi uvicorn chạy một tiến trình
(không ``--workers``), đúng như cách chạy hiện tại.

Màu lấy theo VỊ TRÍ tài khoản trong ``auth/users.json`` chứ không băm tên: băm thì hai người
có thể trùng màu, mà trùng màu là hỏng đúng cái việc bảng này sinh ra để làm.
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
_DUONG_DAN = _ROOT / "data" / "phan_cong.json"
_LOCK = threading.Lock()

# Tám màu tách bạch cả với mắt lẫn khi in đen trắng (độ sáng khác nhau). Đủ cho 5 tài khoản
# hiện có, còn dư chỗ nếu thêm người.
BANG_MAU = [
    "#f97316",  # cam
    "#2563eb",  # lam
    "#16a34a",  # lục
    "#9333ea",  # tím
    "#db2777",  # hồng
    "#0891b2",  # lơ
    "#ca8a04",  # vàng đất
    "#dc2626",  # đỏ
]


def mau_cua(username: str) -> str:
    """Màu cố định của một tài khoản, giống nhau trên mọi máy."""
    from app.core.auth import load_users

    ds = list(load_users().keys())
    u = (username or "").strip().lower()
    if u in ds:
        return BANG_MAU[ds.index(u) % len(BANG_MAU)]
    # Tài khoản lạ (token cũ, user bị xoá khỏi tệp): vẫn phải có màu ổn định, đừng để rơi
    # về màu trắng vì trắng nghĩa là "chưa ai nhận".
    return BANG_MAU[sum(map(ord, u)) % len(BANG_MAU)]


def _bay_gio() -> str:
    return datetime.now(timezone.utc).isoformat()


def _bang_rong() -> dict:
    return {"de_bai": [], "nhan": {}, "ket_qua": {}, "nen": {}}


def _doc() -> dict:
    if not _DUONG_DAN.exists():
        return _bang_rong()
    try:
        d = json.loads(_DUONG_DAN.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return _bang_rong()
    for k, v in _bang_rong().items():
        d.setdefault(k, v)
    return _chuan_ket_qua(d)


def _chuan_ket_qua(d: dict) -> dict:
    """Nâng cấp ``ket_qua`` dạng CŨ (một kết quả/câu) sang dạng theo từng người.

    Tệp trên đĩa có thể còn là bản của phiên trước: ``ket_qua[qid]`` mang thẳng các trường
    kết quả kèm khoá ``user``. Dạng mới là ``{username: kết quả}`` để HAI NGƯỜI cùng chốt
    một câu không ai mất đáp án của ai. Chuẩn hoá NGAY LÚC ĐỌC nên bảng, run-json và mọi
    đường ghi đều thấy một dạng; tệp được nâng cấp hẳn ở lần ghi kế tiếp.
    """
    for qid, v in list((d.get("ket_qua") or {}).items()):
        if (isinstance(v, dict) and v
                and all(isinstance(x, (str, int, list)) or x is None for x in v.values())
                and str(v.get("user") or "").strip()):
            d["ket_qua"][qid] = {str(v["user"]): v}
    return d


def _ghi(d: dict) -> None:
    """Ghi qua tệp tạm rồi os.replace — sập giữa chừng không để lại JSON cụt."""
    _DUONG_DAN.parent.mkdir(parents=True, exist_ok=True)
    tam = _DUONG_DAN.with_suffix(".json.tmp")
    tam.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tam, _DUONG_DAN)


def doc_bang() -> dict:
    with _LOCK:
        return _doc()


def dat_de_bai(items: list[dict]) -> dict:
    """Đẩy bộ đề lên bảng. GIỮ LẠI nhãn của những câu vẫn còn trong bộ đề mới.

    Đêm thi đề có thể được đẩy lại (bổ sung câu, sửa chữ). Xoá sạch nhãn mỗi lần đẩy thì công
    phân chia của cả nhóm mất trắng; nên chỉ bỏ nhãn của câu KHÔNG còn trong đề.
    """
    with _LOCK:
        d = _doc()
        # Ảnh chụp bảng CŨ trước khi đè. Đây là thao tác phá duy nhất ở đây: kéo nhầm một
        # phần bộ đề (chỉ đợt 2 thay vì cả hai) là mọi nhãn và chốt của những câu không còn
        # trong đề mới bị xoá ngay dưới đây, mà _ghi dùng os.replace nên không còn gì để lấy
        # lại. Giữa đêm thi thì đó là công cả nhóm mất trắng, không có nút hoàn tác.
        if d.get("de_bai") and (d.get("nhan") or d.get("ket_qua")):
            _DUONG_DAN.parent.mkdir(parents=True, exist_ok=True)
            _DUONG_DAN.with_suffix(".bak.json").write_text(
                json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        d["de_bai"] = [
            {"qid": str(it["qid"]), "task": (it.get("task") or "kis").lower(),
             "text": it.get("text") or ""}
            for it in items if it.get("qid")
        ]
        con_lai = {c["qid"] for c in d["de_bai"]}
        d["nhan"] = {k: v for k, v in d["nhan"].items() if k in con_lai}
        d["ket_qua"] = {k: v for k, v in d["ket_qua"].items() if k in con_lai}
        d["nen"] = {k: v for k, v in d["nen"].items() if k in con_lai}
        d["cap_nhat"] = _bay_gio()
        _ghi(d)
        return d


def dat_nen(items: list[dict]) -> dict:
    """Lớp NỀN do máy chạy mẻ sinh ra — mỗi câu một pool hàng nộp, KHÔNG phải chốt.

    Vì sao cần: câu không ai kịp chốt trước đây rơi thẳng ra khỏi ``run.json``, không có CSV,
    tức chắc chắn 0 điểm. 24 câu chia 5 người dưới sức ép thời gian thì kiểu gì cũng có câu
    như vậy, mà máy chạy nó hết ~14s và cho ra thứ có kỳ vọng lớn hơn 0.

    Nền KHÔNG đụng vào ``nhan``: nó không phải người, không được chiếm câu của ai, và không
    được làm câu trông như đã có người lo.

    Giữ NGUYÊN cả pool chứ không rút về một khung: điểm là trung bình R-Score tốt nhất ở
    top-{1,5,20,50,100} nên hàng dưới hàng đầu chỉ có cộng thêm. Rút về một khung là vứt gần
    hết giá trị của lượt chạy mẻ.

    Câu không có trong đề bị bỏ qua — nền của một bộ đề cũ không được lẫn vào bộ đề đang chạy.
    """
    with _LOCK:
        d = _doc()
        trong_de = {c["qid"] for c in d["de_bai"]}
        for it in items:
            qid = str(it.get("qid") or "").strip().lower()
            hits = [h for h in (it.get("hits") or []) if h.get("video_id")]
            if not qid or qid not in trong_de or not hits:
                continue
            d["nen"][qid] = {"hits": hits, "ts": _bay_gio()}
        d["cap_nhat"] = _bay_gio()
        _ghi(d)
        return d


def nhan_cau(qid: str, username: str, ten: str) -> tuple[bool, dict]:
    """Nhận một câu. Người đến TRƯỚC giữ câu; người sau nhận lại đúng chủ hiện tại.

    Trả ``(co_nhan_duoc, nhan_hien_tai)``. Bấm lại câu mình đang giữ là thành công (không
    coi là tranh chấp) để nút không báo lỗi vô cớ khi người dùng bấm hai lần.
    """
    with _LOCK:
        d = _doc()
        dang_giu = d["nhan"].get(qid)
        if dang_giu and dang_giu.get("user") != username:
            return False, dang_giu
        moi = {"user": username, "ten": ten or username,
               "mau": mau_cua(username), "ts": _bay_gio()}
        d["nhan"][qid] = moi
        d["cap_nhat"] = _bay_gio()
        _ghi(d)
        return True, moi


def chot_cau(qid: str, username: str, ten: str, ket_qua: dict) -> tuple[bool, dict]:
    """Chốt khung/đáp án của một câu để cả nhóm — và người điều phối — soi lại được.

    Chốt tức là đã làm xong câu đó, nên tự nhận luôn nếu câu còn trống. Câu NGƯỜI KHÁC đang
    giữ thì VẪN chốt được: nhãn chỉ là chống soi trùng, không phải khoá — hai người cùng soi
    một câu thì CẢ HAI đáp án phải còn trên bảng, chặn người sau là mất công thật của một
    người. Chốt lại thay thế kết quả CỦA CHÍNH MÌNH, không đụng của người khác.

    Trả ``(chot_duoc, nhan_hien_tai)`` — luôn chốt được; ``nhan_hien_tai`` là chủ nhãn hiện
    tại để UI vẽ đúng màu người giữ.
    """
    with _LOCK:
        d = _doc()
        dang_giu = d["nhan"].get(qid)
        if not dang_giu:
            dang_giu = {"user": username, "ten": ten or username,
                        "mau": mau_cua(username), "ts": _bay_gio()}
            d["nhan"][qid] = dang_giu
        theo_nguoi = d["ket_qua"].get(qid) or {}
        theo_nguoi[username] = {
            "video_id": (ket_qua.get("video_id") or "").strip(),
            "frame_idx": ket_qua.get("frame_idx"),
            # TRAKE: giữ NGUYÊN thứ tự và cả ô trống (None) — rơi một phần tử là mọi mốc sau
            # nó lùi một bậc, và bài nộp sai cả chuỗi chứ không chỉ sai một mốc.
            "moc": list(ket_qua.get("moc") or []),
            "answer": (ket_qua.get("answer") or "").strip(),
            # Ảnh khung đã chốt, để người điều phối soi chéo bằng MẮT chứ không phải đọc số.
            # Chỉ có khi chốt từ khu làm việc (lúc đó trình duyệt đang cầm sẵn URL ảnh); chốt
            # gõ tay trên bảng thì rỗng — `frame_idx` không đổi ra được đường ảnh, vì
            # /keyframe/{video}/{seq} đánh theo THỨ TỰ keyframe chứ không theo số khung.
            "anh": (ket_qua.get("anh") or "").strip(),
            "ghi_chu": (ket_qua.get("ghi_chu") or "").strip(),
            "user": username,
            "ten": ten or username,
            "ts": _bay_gio(),
        }
        d["ket_qua"][qid] = theo_nguoi
        d["cap_nhat"] = _bay_gio()
        _ghi(d)
        return True, dang_giu


def don_bang() -> dict:
    """Xoá nhãn, chốt và nền của MỌI câu — giữ nguyên bộ đề.

    Vì sao cần: ``dat_de_bai`` chỉ dọn những qid KHÔNG còn trong đề mới. Đề các đợt dùng
    chung cách đặt tên (``query-p1-1-kis``), nên đẩy đề đợt sau không dọn được gì và chốt
    của đợt trước bám sang câu hoàn toàn khác — trông y hệt chốt thật, không dấu hiệu gì.

    Đây là thao tác PHÁ và không có nút hoàn tác, nên chép ảnh bảng sang ``.bak.json``
    trước, giống ``dat_de_bai``. Bảng chỉ giữ MỘT bản sao lưu.
    """
    with _LOCK:
        d = _doc()
        if d.get("nhan") or d.get("ket_qua") or d.get("nen"):
            _DUONG_DAN.parent.mkdir(parents=True, exist_ok=True)
            _DUONG_DAN.with_suffix(".bak.json").write_text(
                json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        d["nhan"], d["ket_qua"], d["nen"] = {}, {}, {}
        d["cap_nhat"] = _bay_gio()
        _ghi(d)
        return d


def xoa_de_bai() -> dict:
    """Xoá SẠCH bảng: cả bộ đề lẫn nhãn/chốt/nền — bảng về trống như mới khởi tạo.

    ``don_bang`` giữ bộ đề vì dòng chảy dự kiến là xoá vết rồi ĐẨY ĐỀ MỚI. Nhưng giữa hai
    đợt cần bảng trống thật (đề đã thu, đề mới chưa có) thì để lại câu cũ chính là để lại
    thứ gây nhầm: qid các đợt trùng nhau, một người vào bảng trống-hoá-danh-sách và bấm
    vào câu cũ là nhận nhãn một câu không còn tồn tại. Cùng cơ chế sao lưu ``.bak.json``
    như ``don_bang``.
    """
    with _LOCK:
        d = _doc()
        if d.get("de_bai") or d.get("nhan") or d.get("ket_qua") or d.get("nen"):
            _DUONG_DAN.parent.mkdir(parents=True, exist_ok=True)
            _DUONG_DAN.with_suffix(".bak.json").write_text(
                json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        d = _bang_rong()
        d["cap_nhat"] = _bay_gio()
        _ghi(d)
        return d


def bo_chot(qid: str, username: str) -> bool:
    """Gỡ kết quả ĐÃ CHỐT CỦA CHÍNH MÌNH. Người khác chốt thì người này không gỡ được.

    Nền của câu chỉ bị gỡ theo khi câu KHÔNG còn chốt nào nữa. Vì sao: ``run.json`` ghép
    chốt + nền (``_hop_chot_va_nen``), gỡ chốt CUỐI CÙNG mà để lại nền thì câu vẫn nộp
    nguyên pool máy — người tưởng đã rút câu về trắng mà thực ra không. Ngược lại còn chốt
    của người khác thì câu vẫn nộp được, pool ấy vẫn có giá trị cộng thêm.

    Lấy lại nền bằng cách chạy lại lớp nền (``dat_nen`` ghi đè theo qid).
    """
    with _LOCK:
        d = _doc()
        theo_nguoi = d["ket_qua"].get(qid)
        if not theo_nguoi or username not in theo_nguoi:
            return False
        theo_nguoi.pop(username)
        if theo_nguoi:
            d["ket_qua"][qid] = theo_nguoi
        else:
            d["ket_qua"].pop(qid, None)
            d["nen"].pop(qid, None)
        d["cap_nhat"] = _bay_gio()
        _ghi(d)
        return True


def tha_cau(qid: str, username: str) -> bool:
    """Thả câu. CHỈ chủ của nhãn được thả.

    Không cho người khác thả tuỳ tiện: giữa đêm thi mà nhãn bị gỡ nhầm thì hai người lại
    nhảy vào cùng một câu, đúng thứ bảng này sinh ra để chặn. Từng có tham số ``ep`` bỏ qua
    phép kiểm này "dành cho người điều phối", nhưng nó đọc thẳng từ thân yêu cầu nên ai
    cũng đặt được — quyền điều phối phải đến từ vai trong phiên, không phải từ JSON.
    """
    with _LOCK:
        d = _doc()
        dang_giu = d["nhan"].get(qid)
        if not dang_giu:
            return False
        if dang_giu.get("user") != username:
            return False
        d["nhan"].pop(qid, None)
        d["cap_nhat"] = _bay_gio()
        _ghi(d)
        return True
