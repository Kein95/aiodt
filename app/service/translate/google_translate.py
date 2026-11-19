"""Google Cloud Translation v2 (chính thức, key-based) — chỉ để ĐỐI CHIẾU bản dịch.

Vì sao không nằm trên hot path: GT dịch literal và hay giữ nguyên tên riêng tiếng Việt —
sai cho CLIP/PE-Core vốn cần mô tả ngoại hình; bộ dịch LLM (expand_query_english) mới là
nguồn chuẩn của engine. GT chỉ phục vụ nút "Soi Google Translate" trong box dịch.

Cách 3 (9router OpenAI-compatible localhost:20128) muốn thay thì đổi đúng hàm này — chữ
ký vào/ra giữ nguyên, endpoint không biết sự tồn tại của provider nào.

urllib (cùng idiom vlm_identity), timeout ngắn, MỌI lỗi về None — caller không bao giờ
500 vì Google.
"""
import html
import json as _json
import urllib.parse as _parse
import urllib.request as _ureq

_TIMEOUT_S = 4.0
_URL = "https://translation.googleapis.com/language/translate/v2"


def dich_google(van_ban: str, api_key: str | None) -> str | None:
    """Dịch vi→en. Trả chuỗi dịch, hoặc None khi thiếu key / chuỗi rỗng / mọi lỗi."""
    if not api_key or not van_ban.strip():
        return None
    try:
        body = _parse.urlencode({
            "q": van_ban, "source": "vi", "target": "en",
            "format": "text", "key": api_key,
        }).encode("utf-8")
        req = _ureq.Request(_URL, data=body, method="POST")
        with _ureq.urlopen(req, timeout=_TIMEOUT_S) as resp:
            data = _json.loads(resp.read().decode("utf-8"))
        # format=text thì API không HTML-escape; unescape vẫn để phòng API đổi hành vi
        ban = html.unescape(data["data"]["translations"][0]["translatedText"]).strip()
        return ban or None
    except Exception:
        return None
