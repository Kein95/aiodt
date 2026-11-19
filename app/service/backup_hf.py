"""Sao lưu dữ liệu làm việc của phiên (bảng phân công, nhật ký) lên dataset HF.

Vì sao tồn tại: toàn bộ trạng thái phiên nằm trong ``<repo>/data/`` trên ĐĨA CỜM của
Colab. Redeploy code đã giữ lại ``data/`` (``GIU_KHI_THAY_CODE``),
nhưng Colab TẮT RUNTIME — hết phiên, đứt mạng lâu, recycle máy — là mất trắng: bảng
phân công ai đang giữ câu nào, mọi chốt, lớp nền máy chạy, nhật ký truy vấn. Giữa đêm
thi đó là công của cả nhóm, và không có nút nào lấy lại được.

Cơ chế: thread nền theo dõi ``mtime`` — tệp nào trong CAC_TEP ĐỔI thì đẩy lên dataset
repo đích do biến AIC_BACKUP_REPO chỉ định (dùng token HF_TOKEN có sẵn trong
môi trường). Chỉ đẩy khi đổi, mỗi tệp vài chục KB nên gần như không tăng tải cho API.

Khôi phục lúc boot: tệp nào KHÔNG CÓ ở local thì kéo về từ HF (runtime mới tinh sau
khi chết). Tệp ĐÃ CÓ local thì LUÔN thắng — ``data/`` sống qua redeploy, mà đè bằng bản
trên HF là xóa sạch công làm sau lần backup cuối cùng.

Tự bật chỉ ở ``ENVIRONMENT=prod`` (Colab viết dòng này vào .env; máy dev có HF_TOKEN
nhưng bảng test local đẩy lên là làm bẩn bản backup chung). Ép bật/tắt: ``AIC_BACKUP=1|0``.
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

from app.core.logger import get_logger

log = get_logger(__name__)

_ROOT = Path(__file__).resolve().parents[2]
DATA = _ROOT / "data"

# Thứ tự không quan trọng nhưng giữ ổn định cho log. `.bak.json` là ảnh chụp trước thao tác phá
# (đẩy đề đè, dọn bảng) — nhỏ, và đúng lúc cần nhất thì local đã mất nên phải đưa theo.
CAC_TEP = [
    "phan_cong.json",
    "phan_cong.bak.json",
    "query_history.jsonl",
    "dang_nhap.jsonl",
]

REPO_MAC_DINH = "YOUR_HF_USER/YOUR_BACKUP_REPO"  # đặt AIC_BACKUP_REPO để ghi đè

_stop = threading.Event()
_thread: threading.Thread | None = None
_dang_chay_lock = threading.Lock()


def _lay_cau_hinh() -> tuple[str | None, str, str]:
    """(token, repo_id, environment). Token ưu tiên env var — serve Colab có sẵn — rồi .env."""
    def tu_env_va_file(khoa: str) -> str:
        v = os.environ.get(khoa, "").strip()
        if not v:
            f = _ROOT / ".env"
            if f.is_file():
                for line in f.read_text(encoding="utf-8").splitlines():
                    if line.startswith(khoa + "="):
                        v = line.split("=", 1)[1].strip()
                        break
        return v

    return (tu_env_va_file("HF_TOKEN") or None,
            os.environ.get("AIC_BACKUP_REPO", REPO_MAC_DINH).strip(),
            tu_env_va_file("ENVIRONMENT") or "dev")


def _duoc_bat() -> bool:
    """Chỉ prod tự bật: .env của MÁY DEV cũng có HF_TOKEN, mà đẩy bảng test local lên
    repo chung là tạo bản backup bẩn — Colab chết runtime lúc nào kéo nhầm về lúc đó.
    Muốn thử nghiệm ở dev thì AIC_BACKUP=1; tắt hẳn ở prod bằng AIC_BACKUP=0.
    """
    if os.environ.get("AIC_BACKUP", "").strip() in ("0", "false", "False"):
        return False
    if os.environ.get("AIC_BACKUP", "").strip() in ("1", "true", "True"):
        return True
    return _lay_cau_hinh()[2] == "prod"


def chon_tep_thay_doi(thu_muc: Path, da_day: dict) -> dict:
    """Tệp nào tồn tại và (mtime_ns, size) khác lần đã đẩy — trả vân tay mới của chính nó.

    Tách hàm thuần để test: watcher thật chỉ là "chọn rồi upload".
    """
    doi = {}
    for ten in CAC_TEP:
        p = thu_muc / ten
        try:
            st = p.stat()
        except OSError:
            continue  # chưa từng tồn tại (vd .bak.json) — không có gì để đẩy
        van_tay = (st.st_mtime_ns, st.st_size)
        if da_day.get(ten) != van_tay:
            doi[ten] = van_tay
    return doi


def mot_vong(api, thu_muc: Path, da_day: dict, repo_id: str) -> None:
    """Một lượt quét-đẩy. Thất bại mạng thì KHÔNG ghi vân tay — lượt sau tự thử lại."""
    for ten, van_tay in chon_tep_thay_doi(thu_muc, da_day).items():
        try:
            api.upload_file(
                repo_id=repo_id,
                path_or_fileobj=str(thu_muc / ten),
                path_in_repo=f"session/{ten}",
                repo_type="dataset",
            )
        except Exception as exc:  # noqa: BLE001 — thread nền, hỏng một tệp không được giết cả lượt
            log.warning("backup_hf: day %s that bai: %s", ten, exc)
            continue
        da_day[ten] = van_tay


def _vong_lap(token: str, repo_id: str, giay: float) -> None:
    from huggingface_hub import HfApi  # import trong hàm: app vẫn chạy khi thiếu package

    api = HfApi(token=token)
    da_day: dict = {}
    while not _stop.wait(giay):  # wait() trả True khi có lệnh dừng
        mot_vong(api, DATA, da_day, repo_id)
    # Lệnh dừng = app đang tắt: đẩy nốt một lượt trong CHÍNH thread này — chốt ở phút
    # cuối phải lên HF trước khi uvicorn chết, và đây là chỗ duy nhất còn cầm `da_day`.
    mot_vong(api, DATA, da_day, repo_id)


def khoi_phuc(thu_muc: Path = DATA, tai_ve=None, han_giay: float = 90.0) -> list[str]:
    """Kéo từ HF về những tệp còn thiếu local. Trả danh sách tên đã phục hồi.

    ``tai_ve(repo_id, ten) -> Path``: điểm bơm để test; mặc định dùng hf_hub_download.
    Tệp chưa từng backup (repo chưa có) là tình huống BÌNH THƯỜNG lần chạy đầu — im lặng.
    ``han_giay``: hạn TỔNG của cả loạt — khoi_phuc chạy TRƯỚC yield của lifespan nên một
    HF kẹt mạng không được phép giữ chân boot bấy lâu (watchdog notebook đếm từng 30s và
    bắn thêm serve_app khi /health im lặng). Hết hạn thì phục hồi phần đã xong, bỏ dở
    phần còn lại — runtime vẫn sống, lượt backup sau tự lấp.
    """
    token, repo_id, _ = _lay_cau_hinh()
    if not _duoc_bat() or not token:
        return []
    bat_dau_luc = time.monotonic()

    def _mac_dinh(r: str, ten: str) -> Path:
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(r, f"session/{ten}", repo_type="dataset", token=token))

    ve = []
    for ten in CAC_TEP:
        if time.monotonic() - bat_dau_luc > han_giay:
            con_lai = [t for t in CAC_TEP if not (thu_muc / t).exists() and t not in ve]
            log.warning("backup_hf: khoi phuc het han %.0fs — bo %d tep: %s", han_giay,
                        len(con_lai), con_lai)
            break
        if (thu_muc / ten).exists():
            continue  # local luôn thắng — xem docstring module
        try:
            nguon = (tai_ve or _mac_dinh)(repo_id, ten)
            thu_muc.mkdir(parents=True, exist_ok=True)
            (thu_muc / ten).write_bytes(Path(nguon).read_bytes())
            ve.append(ten)
            log.info("backup_hf: khoi phuc %s tu HF", ten)
        except Exception:  # noqa: BLE001 — chưa backup bao giờ / HF không tới: boot vẫn tiếp
            continue
    return ve


def bat_dau() -> bool:
    """Khởi động watcher. Trả True nếu thật sự chạy (có token + không bị tắt bằng env)."""
    global _thread
    if not _duoc_bat():
        return False
    token, repo_id, _ = _lay_cau_hinh()
    if not token:
        log.info("backup_hf: khong co HF_TOKEN — khong sao luu tu dong (binh thuong o dev)")
        return False
    with _dang_chay_lock:
        if _thread and _thread.is_alive():
            return True
        _stop.clear()
        giay = float(os.environ.get("AIC_BACKUP_INTERVAL", "20") or 20)
        _thread = threading.Thread(
            target=_vong_lap, args=(token, repo_id, giay), daemon=True,
            name="backup-hf",  # tên để nhận ra trong log/py-spy khi nghi ngờ nó nghẽn
        )
        _thread.start()
    return True


def dung_lai() -> None:
    """Dừng watcher — thread tự đẩy nốt một lượt cuối trước khi thoát (xem _vong_lap)."""
    global _thread
    with _dang_chay_lock:
        t = _thread
        _thread = None
    if not t or not t.is_alive():
        return
    _stop.set()
    t.join(timeout=30)
