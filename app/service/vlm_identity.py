"""Repo THẬT mà vLLM cục bộ đang phục vụ — vì cái tên đã từng bị ghim đè.

Đến 29/08/2026, `scripts/serve_local_vllm.py` truyền `--served-model-name qwen3-vl-30b-a3b-instruct`
bất kể trọng số là gì, để tầng local của `caption_chain` resolve được mà không phải sửa app. Cái giá
là **mọi chỗ đọc tên model đều nói dối** khi ta phục vụ một repo khác: đo 17/08, endpoint khai
`id = "qwen3-vl-30b-a3b-instruct"` trong khi trọng số thật là `Qwen/Qwen3.8-27B-FP8`. Ghim đã BỊ
bỏ (xem mục 29/08 ở cuối); phần còn lại của module vẫn giữ nguyên giá trị: bóc tên thật ra từ
payload của mỗi engine, vì giờ server lấy tên từ đường repo mà mỗi engine khai khác nhau.

OpenAI schema có sẵn chỗ cho sự thật và vLLM điền đúng: `root` = đường model thật.

    {"id": "qwen3-vl-30b-a3b-instruct",   <- nhan (--served-model-name)
     "root": "Qwen/Qwen3.8-27B-FP8",      <- SU THAT
     "owned_by": "vllm", "max_model_len": 8192}

Không có hàm này thì mỗi manifest phép đo ghi một cái tên sai, và ba ngày sau không ai đọc lại
được số của mình.

SGLANG PHÁ ĐÚNG CƠ CHẾ NÀY (đo 22/08, phiên A chạy SGLang 0.5.17)

SGLang chép luôn `--served-model-name` vào `root`, nên `root == id` và trường "sự thật" chỉ
lặp lại cái nhãn:

    {"id": "qwen3-vl-30b-a3b-instruct", "root": "qwen3-vl-30b-a3b-instruct",
     "owned_by": "sglang"}                       <- trong so THAT: cyankiwi/Qwen3.8-27B-AWQ-INT4

Bảng /health in ra "VLM (trọng số thật): qwen3-vl-30b-a3b-instruct" — tức chính lớp lỗi module
này sinh ra để đóng, mở lại nguyên vẹn, chỉ khác nhà cung cấp. Hai chốt vá:

  1. `root == id` là KHÔNG BIẾT, không phải sự thật (xem `parse_models_payload`).
  2. Hỏi tiếp `/get_model_info` — SGLang khai `model_path` ở đó, và vLLM không có route này
     nên nhánh vLLM không đổi hành vi.

LLAMA-SERVER (phiên A đổi engine 27/08) LẠI THIẾU HẲN TRƯỜNG "SỰ THẬT" (đo trên payload thật
`{"id": "qwen3-vl-30b-a3b-instruct", ..., "owned_by": "llamacpp"}` — không `root`, không
`parent`). `parse_models_payload` đã coi thiếu `root` là None từ chốt vá 1, nên nhánh này
KHÔNG CẦN sửa gì để không vỡ — nó vốn fail-soft. Cái duy nhất thêm là chốt vá 3, đối xứng với
chốt vá 2: llama-server không có `/get_model_info` (route đó là của SGLang) nhưng có `/props`
ở gốc server, khai `model_path` là đường GGUF đang nạp.

29/08/2026 — BỎ GHIM: `--served-model-name` không còn tồn tại ở serve_local_vllm.py.

Đổi repo liên tục (qwen3-vl-30b AWQ/BF16 → Qwen3.8-27B → GGUF Flash-Next) làm cái nhãn nói
dối còn tệ hơn lợi ích "tier resolve không phải sửa app". Từ nay: launcher KHÔNG truyền cờ,
server phục vụ dưới ĐƯỜNG REPO thật, và tier local tự hỏi `/v1/models` lấy `id` để định tuyến
(`local_vlm_served_id` — dùng bởi `llm_factory._local_tier`). Hệ quả cho `parse_models_payload`:
với vLLM thuần không ghim, `id == root` — không phân biệt được với SGLang chép nhãn, lẽ ra phải
trả None. Cứu bằng một luật rành mẽ: **nhãn ghim luôn là tên trơn không gạch chéo** (cả 3 payload
thật trên đều thế), nên `id` CÓ "/" thì không thể là nhãn ghim — nó là đường repo/GGUF, trả về
ngay, không cần hỏi route thứ hai. Nhan nhãn trơn vẫn là KHÔNG BIẾT như cũ.
"""
from __future__ import annotations

import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

# Cache của `local_vlm_repo` (xuất xứ): cả thành công lẫn thất bại đều 60s — đây là thông tin
# cho /health + manifest, đọc lại mỗi 8s trong lúc vLLM chết là lãng phí; vLLM đổi repo giữa
# phiên là chuyện đã xảy ra (17/08) nên TTL ngắn là đủ. Routing (`_id_cache` phía dưới) thì
# NGHỊCH LẠI: thành công 60s, thất bại chỉ 20s — vì nó nằm trên đường nóng của mỗi request.
_TTL_S = 60.0
_cache: dict[str, tuple[float, str | None]] = {}
# Cache riêng cho routing (`local_vlm_served_id`): thành công 60s, THẤT BẠI 20s — khác
# `_cache` (chỉ cache thành công) vì hàm routing nằm trên đường nóng của MỖI request tới
# tier local, không phải mỗi lần /health.
_TTL_S_TRONG = 20.0
_id_cache: dict[str, tuple[float, str | None]] = {}


def parse_models_payload(payload: dict) -> str | None:
    """`root` của model đầu tiên, hoặc None. Tách riêng để test được bằng payload thật."""
    data = (payload or {}).get("data") or []
    if not data:
        return None
    first = data[0] or {}
    # `root` mới là repo. KHÔNG rơi về `id`: `id` luôn có mặt và luôn trông hợp lệ, nên rơi về
    # nó biến "không biết" thành "biet sai" — im lặng, đúng lớp lỗi tệ nhất.
    root = first.get("root")
    if isinstance(root, str) and root and root != first.get("id"):
        return root
    # 29/08 bỏ ghim: `id` là đường repo server nhận từ CLI, KHÔNG còn nhãn đè. Nhưng SGLang
    # chép-nhãn vẫn sống ở nơi khác, nên `id` TRƠN (không "/") vẫn có thể là nhãn — coi đó là
    # KHÔNG BIẾT, để `local_vlm_repo` hỏi tiếp /get_model_info, /props. `id` có gạch chéo thì
    # không thể là nhãn ghim (nhãn ghim luôn trơn — cả 3 payload thật trong module docstring)
    # và gần như chắc chắn là đường repo/GGUF: trả về nó.
    mid = first.get("id")
    if isinstance(mid, str) and "/" in mid:
        return mid
    return None


def parse_models_id(payload: dict) -> str | None:
    """`id` của model đầu tiên — TÊN ĐỂ GỌI (`model=`), không phải xuất xứ. Tách để test."""
    data = (payload or {}).get("data") or []
    if not data:
        return None
    mid = (data[0] or {}).get("id")
    return mid if isinstance(mid, str) and mid else None


def local_vlm_repo(base_url: str, timeout: float = 2.0) -> str | None:
    """Repo thật vLLM đang phục vụ tại `base_url` (…/v1). None khi không hỏi được.

    Fail-soft có chủ đích: đây là thông tin xuất xứ, không phải cổng chặn. vLLM chết thì
    `/health` vẫn phải trả lời được — trạng thái chết đã có chỗ khác báo.
    """
    now = time.monotonic()
    hit = _cache.get(base_url)
    if hit is not None and now - hit[0] < _TTL_S:
        return hit[1]
    repo = _hoi(base_url.rstrip("/") + "/models", timeout, parse_models_payload)
    if repo is None:
        # `/v1/models` không khai được gì thêm (SGLang lặp nhãn vào `root`; llama-server
        # không có trường `root`). Hai route "sự thật" còn lại đều treo ở GỐC server, không
        # dưới `/v1`, nên bỏ `/v1` đi rồi thử lần lượt: SGLang có `/get_model_info`,
        # llama-server (PR#27742) có `/props`. Route nào không tồn tại thì 404/refuse, `_hoi`
        # tự fail-soft về None — vLLM/SGLang không đi tới nhánh sau vì đã dừng ở nhánh trước.
        goc = base_url.rstrip("/")
        goc = goc[: -len("/v1")] if goc.endswith("/v1") else goc
        repo = _hoi(goc + "/get_model_info", timeout,
                    lambda p: (p or {}).get("model_path") or None)
        if repo is None:
            repo = _hoi(goc + "/props", timeout,
                        lambda p: (p or {}).get("model_path") or None)
    _cache[base_url] = (now, repo)
    return repo


_HOI_EXECUTOR: ThreadPoolExecutor | None = None


def _hoi(url: str, timeout: float, doc) -> str | None:
    """Chạy HTTP trong executor và TỰ GIỚI HẠN thời gian chờ.

    `urlopen(timeout=...)` KHÔNG bận buộc DNS (`getaddrinfo` không chịu timeout đó), mà tầng
    local sau 2 phiên Colab nằm sau tên miền thật. Caller gồm `_local_tier` — chạy TRONG
    event loop của API: một lần phân giải treo là cả API đứng cùng. `future.result(timeout)`
    bận buộc được mặt đồng hồ của người gọi; thread kẹt DNS sẽ tự chết theo resolver timeout
    của OS và executor 2 worker vẫn còn một worker cho lần hỏi sau.
    """
    global _HOI_EXECUTOR
    if _HOI_EXECUTOR is None:
        _HOI_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="vlm-id")

    def _chay():
        req = urllib.request.Request(url, headers={"User-Agent": "aic-health/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return doc(json.loads(resp.read().decode("utf-8", "replace")))

    try:
        ra = _HOI_EXECUTOR.submit(_chay).result(timeout=timeout + 0.5)
    except Exception:  # noqa: BLE001 — xuất xứ/routing là best-effort, xem docstring
        return None
    return ra if isinstance(ra, str) and ra else None


def local_vlm_served_id(base_url: str, timeout: float = 2.0) -> str | None:
    """Tên model server ĐANG phục vụ tại `base_url` (…/v1) — để ĐỊNH TUYẾN, không phải xuất xứ.

    Khác `local_vlm_repo` (đuổi theo `root`, cố tình không rơi về `id`): để GỌI được thì
    request `model=` phải mang đúng `id` server nhận. Từ 29/08 launcher không còn ghim
    `--served-model-name` (đổi repo liên tục thì nhãn ghim nói dối trong mọi log/manifest),
    nên đây là DUY NHẤT cách tier local biết phải báo tên gì. Không hỏi được → None; caller
    (`llm_factory._local_tier`) tự fallback về `caption_model` — server không phục vụ model
    đó thì request 404 và failover như mọi tier khác, rồi hỏi lại ở request sau.

    Thất bại cũng được cache NGAN (20s), khác "chỉ cache thành công" của `local_vlm_repo`:
    hàm này chạy trong mỗi lần dựng tier local; vLLM treo lơ lửng thì mỗi request phải chờ
    hết timeout mới biết chết. 20s đủ ngắn để bắt kịp vLLM vừa khởi động lại, đủ dài để
    một request chậm không biến cả loạt request chậm theo.
    """
    now = time.monotonic()
    hit = _id_cache.get(base_url)
    if hit is not None:
        if now - hit[0] < (_TTL_S if hit[1] else _TTL_S_TRONG):
            return hit[1]
    mid = _hoi(base_url.rstrip("/") + "/models", timeout, parse_models_id)
    _id_cache[base_url] = (now, mid)
    return mid


def describe(settings) -> dict:
    """Khối `models` cho /health và manifest: cấu hình + repo thật của tầng local."""
    out = {
        "vn_encoder": settings.vn_encoder_model,
        "visual_encoder": f"{settings.visual_encoder_model} ({settings.visual_encoder_pretrained})",
        "vlm_serving_mode": getattr(settings, "vision_serving_mode", None),
        "vlm_served_name": settings.caption_model,
        "vlm_served_id": None,
        "vlm_repo": None,
    }
    if out["vlm_serving_mode"] == "local":
        # "local" nói ai vận hành tầng đó, không nói nó ở đâu. Dưới cấu hình hai phiên Colab
        # nó nằm sau tên miền thật + TLS + CDN, và 2s — vốn rộng rãi với localhost — thường
        # hết trước khi bắt tay xong. Hỏng ở đây không ném lỗi, chỉ ghi `vlm_repo: null` vào
        # MỌI manifest của cả buổi: mất đúng bằng chứng máy đọc được về model nào đã sinh ra
        # số, trong khi `--served-model-name` đang cố tình nói dối để tier resolve được.
        # Giữ 2s cho localhost: /health chậm là thứ đã làm watchdog giết nhầm API 19/08.
        url = settings.vision_local_base_url
        o_xa = not ("localhost" in url or "127.0.0.1" in url)
        t = 8.0 if o_xa else 2.0
        out["vlm_repo"] = local_vlm_repo(url, timeout=t)
        # Tên server THỰC SỰ phục vụ (tier local đang định tuyến theo nó). Sau 29/08 bỏ ghim,
        # khi `vlm_repo` bằng None (vLLM thuần: root == id, không tách được khỏi nhãn SGLang)
        # thì chính trường này mang danh tính thật của model đang sinh ra số.
        out["vlm_served_id"] = local_vlm_served_id(url, timeout=t)
    return out
