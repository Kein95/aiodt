"""Decompose a TRAKE query into ordered sub-events.

BTC TRAKE queries enumerate the events EXPLICITLY, one per line, as ``E1: …``,
``E2: …`` (usually after a shared preamble line that sets the scene). When those
markers are present we split on them DETERMINISTICALLY — the event COUNT is given
by BTC and must never be re-derived by an LLM: a wrong count is a wrong submission
(answer expects N events, you emit N≠ → the row is malformed / mis-scored).

Only genuinely marker-less, free-form queries fall back to the LLM decomposition
chain (see ``text_chain``) and then to a heuristic split on Vietnamese sequence
connectors ("sau đó", "rồi", commas, →). Always returns at least one SubEvent.
"""
from __future__ import annotations

import re

from app.core.logger import get_logger
from app.factory.llm_factory import LlmFactory
from app.schema.trake import SubEvent

log = get_logger(__name__)

# Explicit BTC event marker: a line beginning with "E<number>" (tolerate stray spaces /
# lowercase). Dau hai cham la TUY CHON: de so tuyen 21/08 viet "E1 Khoanh khac..." khong co
# `:`, ban cu tra [] va roi xuong `_heuristic_split` — no cat theo dau phay/"sau do" va ra 4
# moc cho mot de 3 su kien. Phu luc A muc A.3 doi so Frame ID KHOP CHINH XAC so event, nen
# lech mot moc la ca cau bi loai. Van doi khoang trang sau nhan de "E1" dinh lien chu khong
# bi nhan nham la moc.
_EVENT_MARKER = re.compile(r"^\s*E\s*\d+\s*(?::\s*|\s+)", re.IGNORECASE)
# Cung mot moc nhung KHONG doi dau dong — dung cho truy van dan vao giao dien tren
# mot dong lien. Phai khop voi `_RE_EVENT_MARKER` cua scripts/build_submission.py:
# hai ben lech nhau thi bo dung so su kien nay lai bao lech so su kien kia.
_EVENT_MARKER_INLINE = re.compile(r"\bE\s*\d+\s*(?::\s*|\s+)", re.IGNORECASE)

_CONNECTORS = re.compile(
    r"\s*(?:,|;|->|→|\bsau đó\b|\bsau khi\b|\brồi\b|\btiếp theo\b|\bthen\b)\s*",
    re.IGNORECASE,
)


def _marker_split(query: str) -> list[SubEvent]:
    """Split an explicit "E1: … / E2: …" BTC query; ``[]`` when it has no markers.

    Two real-corpus hazards this guards against:
    - **Shared preamble.** 6/7 BTC TRAKE queries open with a scene-setting line
      ("Đoạn video múa lân màu vàng đen trắng, tìm các sự kiện sau:") that applies
      to every event. We append it to each event so per-event search keeps the
      disambiguating context instead of searching "Lân quay vòng…" context-free.
    - **Unreliable marker numbers.** BTC mistypes the numbering — real files contain
      ``E1 E2 E2 E4`` and ``E1 E2 E2``. ``order`` therefore comes from LINE POSITION,
      never the printed digit; trusting the digit would collide orders and break the
      per-video DP alignment.

    Line-based on purpose: every BTC query FILE is newline-separated, and the
    continuation-rejoin below needs lines. The one-physical-line form is handled by
    ``_inline_marker_split`` — see its docstring for why that case is now real.
    """
    lines = [ln.strip() for ln in query.splitlines() if ln.strip()]
    first = next((i for i, ln in enumerate(lines) if _EVENT_MARKER.match(ln)), None)
    if first is None:
        return []  # free-form query → caller uses the LLM / heuristic path
    preamble = " ".join(lines[:first]).strip()
    bodies: list[str] = []
    for ln in lines[first:]:
        if _EVENT_MARKER.match(ln):
            bodies.append(_EVENT_MARKER.sub("", ln).strip())
        elif bodies:  # a wrapped continuation of the current event → re-join it
            bodies[-1] = f"{bodies[-1]} {ln}".strip()
    bodies = [b for b in bodies if b]
    return [
        SubEvent(
            # Mồi (preamble) ghép SAU mô tả, không đứng trước — khớp ``tachSuKien`` bên
            # frontend (utils/tach-trake.js). Trần đọc thật của bộ mã hoá ~20 token:
            # preamble GIỐNG HỆT nhau ở n câu, đặt lên đầu là n truy vấn tiêu trọn phần
            # được đọc kĩ vào cùng một đoạn chữ còn phần phân biệt chúng rơi vào vùng
            # đọc nhạt — n cột trả về cùng một cảnh. Mồi cuối vẫn giữ chỗ dựa định vị
            # video ("cắt nấm" của video nấu nấm, không phải nấm của kho nào).
            description=f"{body} {preamble}".strip() if preamble else body,
            keywords=[],
            order=i,
        )
        for i, body in enumerate(bodies)
    ]


def _inline_marker_split(query: str) -> list[SubEvent]:
    """Cùng phép tách khi CẢ truy vấn nằm trên MỘT dòng vật lý; ``[]`` nếu không phải dạng đó.

    Tệp BTC phát ra xuống dòng mỗi sự kiện, nên ``_marker_split`` đủ cho đường batch. Nhưng
    truy vấn gõ/dán vào GIAO DIỆN thì thường là một dòng liền — đo 17/08 trên máy thật:

        "Cảnh hoạt động của một chiếc xe buýt điện màu xanh.  E1: …  E2: …  E3: …"

    Không dòng nào *bắt đầu* bằng ``E<số>:`` nên phép tách tất định trả rỗng và ``decompose``
    rơi xuống đường LLM. Đó chính là điều docstring đầu module cấm: **số sự kiện do BTC cho,
    không được để LLM suy lại**. Hậu quả quan sát được: LLM ngắt lại theo ý nó, E2 ("bàn tay
    tài xế đặt lên vô-lăng") lĩnh khung của E1 ("hành khách bước qua cửa xe") — đúng video,
    đúng đoạn, sai ô.

    Đòi ÍT NHẤT hai mốc: một chuỗi ``E5:`` lạc trong văn xuôi không được phép biến câu hỏi
    thành TRAKE nhiều sự kiện.
    """
    parts = _EVENT_MARKER_INLINE.split(query)
    if len(parts) < 3:      # [preamble, body1, body2, …] — dưới 3 nghĩa là <2 mốc
        return []
    preamble = parts[0].strip()
    bodies = [p.strip() for p in parts[1:] if p.strip()]
    if len(bodies) < 2:
        return []
    return [
        SubEvent(
            # Mồi SAU mô tả — cùng lý do và cùng hướng với `_marker_split` ở trên.
            description=f"{body} {preamble}".strip() if preamble else body,
            keywords=[],
            order=i,
        )
        for i, body in enumerate(bodies)
    ]


def _heuristic_split(query: str) -> list[SubEvent]:
    parts = [p.strip() for p in _CONNECTORS.split(query) if p.strip()]
    if len(parts) < 2:
        parts = [query.strip()]
    return [SubEvent(description=p, keywords=[], order=i) for i, p in enumerate(parts)]


async def decompose(settings, query: str) -> list[SubEvent]:
    """Return ordered SubEvents.

    Explicit ``E1:/E2:`` markers (the BTC format) → deterministic split, no LLM.
    Otherwise → LLM decomposition, else heuristic connector split.
    """
    marked = _marker_split(query) or _inline_marker_split(query)
    if marked:
        return marked

    raw: list[dict] = []
    try:
        raw = await LlmFactory(settings).text().decompose_trake(query)
    except Exception as exc:  # noqa: BLE001 — missing key / network → heuristic
        log.warning("trake_decompose_llm_failed", error=str(exc))

    events = [
        SubEvent(
            description=str(ev["description"]),
            keywords=list(ev.get("keywords", [])),
            en_queries=list(ev.get("en_queries", [])),
            objects=list(ev.get("objects", [])),
            order=int(ev.get("order", i)),
        )
        for i, ev in enumerate(raw)
        if ev.get("description")
    ]
    return events or _heuristic_split(query)
