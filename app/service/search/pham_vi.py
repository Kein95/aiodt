"""Phạm vi chủ đề — soft boost theo prefix video, KHÔNG LOẠI CỨNG.

Chip phạm vi ở /copilot + /kis gửi khoá nhóm (vd ``nau_an``); backend map sang
prefix video (L26…) và CỘNG điểm các hit thuộc nhóm, không trừ điểm nhóm nào.
GT đối chiếu 3 bộ đề cho thấy ~20–30% câu cùng chủ đề rơi nhóm lân cận (nấu
ăn theo GT có lúc nằm L27/L30), nên hard filter bị cấm; hệ số cũng cố ý nhỏ
để một hit hạng cao ngoài phạm vi vẫn giữ trước hit trong phạm vi hạng sâu.
"""
from __future__ import annotations

from app.schema.agent import FusedHit

# Khoá nhóm là hợp đồng với UI (frontend/src/components/chip-pham-vi.jsx).
# Thêm nhóm mới về sau = thêm một dòng ở đây, UI tự đọc cùng danh sách khoá.
NHOM_PHAM_VI: dict[str, dict] = {
    "nau_an": {"ten": "Nấu ăn / ẩm thực", "prefixes": ("L26",)},
    # "Thể thao" gộp đua xe (L23) + múa lân (L24): hai nhóm vận động, ma trận
    # centroid 03/09 cho hai cụm gần nhau (0,84) so với phần còn lại.
    "the_thao": {"ten": "Thể thao", "prefixes": ("L23", "L24")},
    "tin_tuc": {"ten": "Tin tức 60 Giây", "prefixes": ("L21", "L22")},
    "bai_giang": {"ten": "Bài giảng / ôn thi", "prefixes": ("L25",)},
    "phong_su": {"ten": "Phóng sự / đời thường", "prefixes": ("L27", "L28", "L29", "L30")},
}

# 0.2 = hit trong phạm vi leo vài bậc hạng gần nhau (khe RRF giữa hai hạng kề
# chỉ vài phần trăm), còn hit hạng 1 ngoài phạm vi vẫn giữ trên hit trong phạm
# vi hạng sâu hơn ~20%. Đã đo top-k có/không boost: chưa (BAO_CAO 03/09) —
# nâng/xuống con số này cần số đo đó trước.
BOOST_ALPHA = 0.2


def prefixes_pham_vi(nhom_keys: list[str] | None) -> tuple[str, ...]:
    """Khoá nhóm → prefix hợp lệ; khoá lạ bỏ qua (không lỗi, không cảnh báo ồn)."""
    keys = nhom_keys or []
    return tuple(
        p
        for k in keys
        if k in NHOM_PHAM_VI
        for p in NHOM_PHAM_VI[k]["prefixes"]
    )


def prefix_video(video_id: str) -> str:
    """'L26_VIVU_…' / 'L21_V001' → 'L26'. Định dạng corpus: prefix đứng trước '_V'."""
    return video_id.split("_", 1)[0].upper()


def boost_pham_vi(hits: list[FusedHit], nhom_keys: list[str] | None,
                  alpha: float = BOOST_ALPHA) -> list[FusedHit]:
    """Cộng điểm hit thuộc phạm vi, giữ nguyên mọi hit khác — chỉ thưởng, không phạt.

    Nhân rrf_score trước MMR/rerank nên hit được thưởng tự nhiên leo hạng qua
    cả hai đường xếp lại; danh sách trả về là chính danh sách đầu vào (đã sửa
    điểm), thứ tự chưa sort tại đây.
    """
    prefixes = prefixes_pham_vi(nhom_keys)
    if not prefixes or not hits:
        return hits
    hop = set(prefixes)
    for h in hits:
        if prefix_video(h.video_id) in hop:
            h.rrf_score *= 1.0 + alpha
    return hits
