"""Nhan dien MA CAU (`query-p1-19-qa`) tu noi dung cau hoi — thuan, chi doc bo de mot lan.

VI SAO SUY TU NOI DUNG, KHONG BAT CLIENT GUI
Giao dien cho go tay, dan tu tep, hoac chay hang loat; chi mot trong ba duong biet minh dang
lam cau nao. Doi chieu theo noi dung thi ca ba deu duoc gan ma, va cac ban ghi CU trong
`query_history.jsonl` cung tra nguoc ra ma duoc ma khong phai ghi lai gi.

Khop CHINH XAC sau khi chuan hoa (NFC, bo khoang trang thua, ha chu thuong). Khong khop mo:
hai cau KIS trong cung mot bo de co the chi khac vai chu, gan nham ma cau vao ban ghi danh
gia thi te hon la de trong — nguoi doc se tin cai nhan sai do.
"""
from __future__ import annotations

import unicodedata
from functools import lru_cache

from extract.common.btc_paths import resolve_query_root


def _chuan_hoa(s: str) -> str:
    return " ".join(unicodedata.normalize("NFC", s or "").split()).lower()


@lru_cache(maxsize=1)
def _bang() -> dict[str, str]:
    """{noi dung da chuan hoa: ma cau}. Cache ca doi tien trinh — bo de khong doi khi dang chay."""
    goc = resolve_query_root()
    out: dict[str, str] = {}
    if not goc.is_dir():
        return out
    for tep in sorted(goc.glob("*/query-*.txt")):
        try:
            noi_dung = _chuan_hoa(tep.read_text(encoding="utf-8"))
        except OSError:
            continue
        # Hai tep trung noi dung thi giu ma DAU tien theo thu tu sap xep, de ket qua on dinh
        # giua cac lan chay thay vi phu thuoc thu tu tra ve cua he tep.
        if noi_dung and noi_dung not in out:
            out[noi_dung] = tep.stem
    return out


def doan_ma_cau(cau_hoi: str) -> str | None:
    """-> ma cau (`query-p1-19-qa`) neu cau hoi trung mot tep trong bo de, nguoc lai None."""
    return _bang().get(_chuan_hoa(cau_hoi))
