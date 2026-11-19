"""Tách MỘT truy vấn thành payload RIÊNG cho từng kênh, thay vì nhân bản cho cả năm kênh.

Vì sao tồn tại
--------------
Hiện `bm25_text` là toàn văn tiếng Việt và nó đi vào cả ba index chữ y nguyên. Đo
2026-08-17 trên 244 truy vấn thật, so từ của truy vấn với văn bản thật của KHUNG VÀNG
(354.125 tài liệu, tách theo tần suất tài liệu, ngưỡng hiếm DF <= 1%):

    từ chung / câu   11,7
       ├─ từ NHÃN    10,2   bên, trái, đường, trời, mây, xanh, áo, màu, đứng, phía
       └─ từ HIẾM     1,5   chặng, km, 13, 56, micro, replay, mekong, neo, cuộn

87% thứ BM25 nhận là từ có mặt khắp kho. Truy vấn xe đạp là ca sáng nhất: `chặng` `km`
`13` khớp đúng OCR `CHẶNG 13 / 0.4 Km` của khung vàng, nhưng ba từ ấy nằm lẫn giữa tám
từ nhãn (`góc` `bên` `trái` `đông` `viên` `đường` `vận` `nhóm`) nên bị trung bình hoá đi.

`routed_fusion.classify_query` ĐÃ hỏi LLM đúng câu hỏi này rồi — "nội dung nằm ở đâu:
visual / spoken / text" — nhưng chỉ giữ lại BA CON SỐ để chỉnh trọng số kênh. Câu trả
lời "chữ trên màn hình là chữ GÌ" bị vứt. Module này giữ nó lại.

Ranh giới đã đo
---------------
- 68% truy vấn có ít nhất một từ hiếm → tách được. 32% không có gì để tách; với nhóm đó
  `onscreen_text` sẽ rỗng, kênh facet im lặng, và BM25 toàn văn vẫn chạy như cũ. Việc
  đoán chữ cho nhóm 32% là của `expand_keywords_vn` (tri thức thế giới), không phải ở đây.
- Cùng MỘT lượt gọi LLM cũng trả `visual_en`, nên bật cờ này KHÔNG thêm độ trễ: nó thay
  chỗ lượt gọi `expand_query_english` chứ không cộng thêm.

Suy biến
--------
Mọi hỏng hóc → `None`, và người gọi quay về đúng đường cũ (dịch EN + BM25 toàn văn).
Không bao giờ ném lỗi: một truy vấn mà LLM trả lời hỏng không được làm chết cả lượt tìm.
"""
from __future__ import annotations

import json
import re

from pydantic import BaseModel, Field

from app.core.logger import get_logger
from app.core.settings import Settings
from app.factory.llm_factory import LlmFactory, use_faithful_en_prompt
from app.service.expansion.query_expander import _en_cached, _en_store

log = get_logger(__name__)


class QueryFacets(BaseModel):
    """Ba payload cho ba loại kênh. Rỗng = kênh đó không có gì để hỏi."""

    visual_en: str = ""
    onscreen_text: list[str] = Field(default_factory=list)
    spoken: list[str] = Field(default_factory=list)


def _sach(items) -> list[str]:
    """Danh sách chuỗi đã bỏ rỗng, bỏ trùng và bỏ cụm một ký tự; giữ nguyên thứ tự.

    Không phải danh sách (LLM hay trả một chuỗi trần thay vì mảng) → `[]`. Bỏ qua còn hơn
    đoán: đoán sai ở đây nghĩa là nhét nguyên câu văn vào đúng chỗ ta vừa dọn sạch.

    Cụm một ký tự bị bỏ vì đo được. Thử thật 2026-08-18 trên 60 truy vấn: độ chuẩn 79%
    (38/48 cụm có thật trong OCR khung vàng), và trong 10 cụm trượt có `"3"`, `"4"`, `"A"`.
    Một ký tự đơn không định vị được gì — nó khớp mọi đồ hoạ có đánh số trong kho — nên nó
    chỉ thêm nhiễu vào đúng kênh ta dựng ra để khử nhiễu.
    """
    if not isinstance(items, list):
        return []
    ra: list[str] = []
    da_thay: set[str] = set()
    for it in items:
        if not isinstance(it, str):
            continue
        t = it.strip()
        if len(re.sub(r"[^0-9A-Za-zÀ-ỹ]", "", t)) < 2:
            continue
        if t and t not in da_thay:
            da_thay.add(t)
            ra.append(t)
    return ra


def parse_facets(raw) -> QueryFacets | None:
    """Đọc trả lời JSON của LLM. `None` khi không dùng được.

    `visual_en` rỗng cũng tính là không dùng được: thiếu nó thì kênh ảnh — kênh mạnh nhất,
    `TASK_PRIORS["kis"]["CLIP"] = 0,91` — không còn gì để hỏi, và người gọi phải quay về
    cầu dịch cũ chứ không được chạy tiếp với một nửa payload.
    """
    if not isinstance(raw, dict):
        return None
    visual = raw.get("visual_en")
    if not isinstance(visual, str) or not visual.strip():
        return None
    return QueryFacets(
        visual_en=visual.strip(),
        onscreen_text=_sach(raw.get("onscreen_text")),
        spoken=_sach(raw.get("spoken")),
    )


def lexical_text(cum: list[str]) -> str:
    """Các cụm → một chuỗi cho BM25. Rỗng → `""` để người gọi bỏ qua kênh.

    Nối bằng dấu cách, không thêm dấu nháy: repo gọi `multi_match`, nó không phân tích
    cú pháp dấu nháy nên nháy chỉ thành ký tự rác trong phân tích từ. Cái ăn tiền ở đây
    không phải khớp cụm mà là **cái không có mặt** — tám từ nhãn của câu gốc.
    """
    return " ".join(cum).strip()


async def extract_query_facets(settings: Settings, query: str) -> QueryFacets | None:
    """Một lượt gọi LLM → payload cho từng kênh. `None` khi hỏng, người gọi về đường cũ.

    Dùng chung tệp `QUERY_EN_CACHE` với cầu dịch dưới tiền tố khoá riêng, nên một lượt
    quét eval phát lại từ đĩa thay vì tính tiền nhà cung cấp mỗi lần chạy lại.
    """
    goc = (query or "").strip()
    if not goc:
        return None
    # Truy vấn NGẮN đi đường cũ. `visual_en` viết theo lối trung thành (giữ mọi chi tiết,
    # trần 55 từ), mà lối ấy đã đo là HẠI dưới 16 từ: `-0,0364` ở nhóm 0-15 từ trong khi
    # `+0,05` ở nhóm 16-40 (xem `_FAITHFUL_MIN_WORDS`). Dưới ngưỡng đó nó không có gì để
    # trung thành với, và bắt đầu bịa chi tiết. Truy vấn BTC thật chạy p50 51-58 từ nên
    # nhóm này hiếm; đổi lấy sự an toàn là rẻ.
    if not use_faithful_en_prompt(goc, 1):
        return None
    khoa = "facet\t%s" % goc
    cu = _en_cached(khoa)
    if cu:
        # Tệp nhớ khai kiểu `list[str]`, nên cất bản JSON dưới dạng MỘT chuỗi thay vì
        # nhét dict vào — giữ đúng hợp đồng của tệp dùng chung với cầu dịch.
        try:
            return parse_facets(json.loads(cu[0]))
        except ValueError:
            log.warning("query_facets_cache_corrupt", query=goc[:120])
    try:
        raw = await LlmFactory(settings).text_for_expansion().extract_query_facets(goc)
    except Exception as exc:  # noqa: BLE001 — về đường cũ, không bao giờ làm chết lượt tìm
        log.warning("query_facets_failed", error=str(exc), query=goc[:120])
        return None
    facets = parse_facets(raw)
    if facets is None:
        log.warning("query_facets_unusable_reply", query=goc[:120])
        return None
    # Chỉ ghi nhớ bản DÙNG ĐƯỢC. Ghi nhớ một lần hỏng là đóng băng sự cố API vào mọi
    # lượt chạy sau của cùng truy vấn (cùng lý do `expand_query_english` không ghi nhớ
    # đường suy biến).
    _en_store(khoa, [facets.model_dump_json()])
    return facets
