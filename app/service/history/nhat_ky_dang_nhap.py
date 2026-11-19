"""Nhật ký đăng nhập — ai vào lúc nào, từ máy nào.

Tách khỏi ``query_log`` vì hai loại bản ghi khác nhau: gộp vào một tệp thì màn "Lịch sử &
Đánh giá" sẽ hiện các lần đăng nhập như thể chúng là truy vấn.

Cùng ràng buộc một-tiến-trình như ``query_log`` bên cạnh (lock trong tiến trình).
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
_DUONG_DAN = _ROOT / "data" / "dang_nhap.jsonl"
_LOCK = threading.Lock()


def ghi(username: str, ten: str, ip: str | None, thanh_cong: bool = True) -> None:
    """Ghi một lần đăng nhập. Nuốt mọi lỗi ghi — không được chặn người dùng vào hệ thống.

    Lần đăng nhập HỎNG không lưu chuỗi đã gõ. Chuỗi đó chưa chắc là tên người dùng: gõ lệch
    một ô là mật khẩu nằm trong đó, mà tệp này vừa nằm trên đĩa vĩnh viễn vừa được
    ``/history/thong-ke`` trả về cho mọi người trong nhóm (bảng phân công dội 4 giây một lần).
    Đếm số lần hỏng theo IP là đủ để nhìn ra ai đang không vào được.
    """
    ban_ghi = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "user": username if thanh_cong else "",
        "ten": (ten or username) if thanh_cong else "(đăng nhập hỏng)",
        "ip": ip,
        "ok": thanh_cong,
    }
    try:
        _DUONG_DAN.parent.mkdir(parents=True, exist_ok=True)
        with _LOCK, _DUONG_DAN.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ban_ghi, ensure_ascii=False) + "\n")
    except OSError:
        pass


def gan_day(limit: int = 200) -> list[dict]:
    """``limit`` bản ghi gần nhất, mới nhất trước."""
    if not _DUONG_DAN.exists():
        return []
    ra: list[dict] = []
    with _LOCK, _DUONG_DAN.open("r", encoding="utf-8") as f:
        for dong in f:
            dong = dong.strip()
            if not dong:
                continue
            try:
                ra.append(json.loads(dong))
            except json.JSONDecodeError:
                continue
    return ra[-limit:][::-1]
