"""LLM client factory — vision (Qwen VLM across relays) + text (DeepSeek).

All clients use OpenAI-compatible endpoints with an ordered fallback chain — when
a tier is rate-limited/exhausted/down, the call fails over to the next. The order is
CHEAPEST-FIRST, a budget decision: the project is self-funded.

VISION chain (29/08): **① Token Plan qwen3.6-flash → ② ZAI glm-5.3-flash**. Ba relay
ai-box/shopaikey/MaaS bị cắt 26/08; ZAI thêm 29/08 làm LƯỚI sau Plan (GLM-5.3-flash có
vision, chưa probe trên keyframe AIC nên chưa được đè lên Plan). Each tier carries its
OWN model id — the gateways do not share a namespace, so a fallback must not be assumed
to keep the model fixed. See ``vision_chain``.

TEXT chain: Token Plan → DeepSeek direct. Riêng EXPANSION (cầu VN→EN nuôi ~82% đề) ĐẢO
lại 29/08: DeepSeek direct trước (đo 1,5s/câu), Plan làm lưới — xem ``_expansion_chain``.
``expansion_model`` can pin a single model to override it, addressed by an explicit
``provider:model`` prefix.

**Gemini was CUT 2026-07-31 by owner decision** — it was the only paid-per-call provider.
It is gone from all three chains AND from ``single_model_chain``, so no config value can
reach it; a stale ``gemini:`` pin now returns ``[]`` and fails loudly instead of billing.
``_kwargs_for`` keeps its Gemini branch on purpose as defence-in-depth, not as a live route.

The GLM tiers were REMOVED 2026-07-30. No GLM key had been present
in .env, so those tiers had been contributing nothing for weeks while still advertising a
fallback that did not exist — the same class of inert path that let a retired bridge model
fail silently in July. Nothing routes through GLM now; re-adding it means re-adding a tier,
not flipping a flag. (z.ai QUAY LẠI 29/08 đúng theo cách đó: ``_zai_tier`` thêm một tier
thật với key đọc từ env — ``ZAI_API_KEY`` — không key thì tier không tồn tại.)

Keys: AIBOX_API_KEY, SHOPAIKEY_API_KEY, QWEN_MAAS_API_KEY, QWEN_PLAN_API_KEY (prepaid,
last tier) · DEEPSEEK_API_KEY (text).
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import NamedTuple, Protocol

from app.core.logger import get_logger
from app.core.settings import Settings
from app.service.vlm_identity import local_vlm_served_id

log = get_logger(__name__)

# A standalone A or B — not the A inside "Ảnh" or a word that merely contains the letter.
_AB_TOKEN = re.compile(r"(?<![A-Za-zÀ-ỹ])([AB])(?![A-Za-zÀ-ỹ])")

# Below this many Vietnamese words, asking for a FULL translation makes the model invent
# detail that was never in the query. Measured 2026-08-10 on a 211-query bed with the
# translations pinned, so the prompt was the only variable between the two runs:
#
#   0-15 words   -0.0364   the faithful prompt has nothing to be faithful TO
#   16-40        +0.0500
#   41-70        +0.0241   the real prelim's regime (its queries run p50 51 words)
#   71+          +0.0545   the real final's regime  (p50 88 words)
#
# The sign flips between the first bucket and the rest, which is what makes this a threshold
# rather than a preference. Overall 0.5431 -> 0.5640 with one prompt for everything; routing
# by length keeps the short queries on the prompt that suits them.
_FAITHFUL_MIN_WORDS = 16

# Full translation, capped at 55 words. Keeps the three rules of the compact prompt that are
# about MEANING (VN proper noun → its appearance, visible things only, de-negation) and drops
# only the length constraint — that is the single variable the measurement above changed.
#
# The 55-word cap is NOT what makes the text fit. PE-Core declares context_length 72, but the
# CLIP family's EFFECTIVE length is far shorter, measured independently three times:
# Long-CLIP (ECCV 2024, arXiv 2403.15378) puts it "below 20" against a declared 77; SIGIR '25
# "Assessing Effective Token Length" (10.1145/3726302.3730326) re-measures the same ~20; and
# DeBias-CLIP (arXiv 2602.22419) explains the cause — long training captions open with a
# summary sentence, so the model learns to concentrate attention on the opening sentence and
# early tokens and aligns weakly over the rest. 55 English words is ~70 BPE tokens, so roughly
# two thirds of what we send is read faintly or not at all.
#
# Rule 6 follows from that, and from arXiv 2511.11216 (positional bias in multimodal embedding
# models: keywords at the START retrieve measurably better than the same keywords at the end;
# their fix is to reorder the query, no retraining). Rule 5 already ranks details by how
# discriminative they are, but only to decide what to DROP — it never said where to PUT what
# survives. Under a ~20-token attention budget those are the same ranking, so rule 6 reuses it
# for order.
#
# NOT YET MEASURED on our bed. The per-length table above was produced by the prompt WITHOUT
# rule 6, so it does not vouch for this. A/B it with eval/pipeline_test_queries/pin_en_via_relay.py,
# which pins translations so the prompt is the only variable — the same method that produced
# the table. Revert this commit if it does not hold.
#
# Sibling: QUERY_FACETS_PROMPT's `visual_en` field feeds the SAME encoder and carries the same
# blind spot, deliberately left alone because settings.query_facet_channels defaults to False.
# Turn that channel on and it needs rule 6 too.
#
# Rule 6 tách riêng vì nó là ARM ĐANG CHỜ ĐO, không phải phần cố định của lời nhắc. Muốn biết
# nó ăn hay không thì phải dựng được bản KHÔNG có nó để so — mà nối cứng vào chuỗi thì không
# dựng được. `faithful_en_prompt(co_rule_6=False)` cho đúng bản đối chứng ấy; đường chạy thật
# vẫn dùng FAITHFUL_EN_PROMPT bên dưới, tức vẫn CÓ rule 6, không đổi hành vi.
RULE_6 = (
    "6. THỨ TỰ QUAN TRỌNG NGANG NỘI DUNG. Bộ mã hoá đọc kĩ khoảng 20 từ ĐẦU rồi nhạt dần, "
    "nên hãy mở câu bằng thứ PHÂN BIỆT NHẤT — đúng những thứ quy tắc 5 bảo giữ lại: vật thể "
    "hiếm, màu lạ, con số, hành động cụ thể. Đẩy bối cảnh chung (bầu trời, đường phố, đám "
    "đông, trong nhà) xuống CUỐI. Đừng mở đầu bằng một câu tóm tắt chung chung rồi mới tả "
    "chi tiết — làm vậy là tiêu hết phần được đọc kĩ vào phần vô ích.\n"
    "   CHỈ ĐỔI THỨ TỰ, KHÔNG RÚT NGẮN: giữ ĐỦ mọi chi tiết như khi chưa sắp lại, cùng độ "
    "dài, chỉ khác vị trí. Bỏ bớt chữ là việc của quy tắc 5 và chỉ khi vượt trần 55 từ.\n"
)

_FAITHFUL_THAN = (
    "Bạn dịch truy vấn tìm video sang tiếng Anh cho bộ mã hoá ảnh CLIP (thiên tiếng Anh).\n"
    "Dịch ĐẦY ĐỦ, giữ MỌI chi tiết thị giác cụ thể: màu sắc, số lượng, chất liệu, vị trí "
    "tương đối, hành động, chữ hiện trên màn hình. KHÔNG tóm tắt, KHÔNG bỏ bớt chi tiết.\n"
    "QUY TẮC:\n"
    "1. Giữ đúng nghĩa gốc, không bịa thêm thứ không có trong truy vấn.\n"
    "2. Nếu truy vấn có ĐỊA DANH, THỰC THỂ VĂN HOÁ, LỄ HỘI hay TÊN RIÊNG Việt Nam mà CLIP "
    "khó hiểu, hãy THAY tên đó bằng MÔ TẢ NGOẠI HÌNH cụ thể (màu sắc, chất liệu, kiến trúc, "
    "trang phục, hình khối) để khớp theo HÌNH DÁNG chứ không theo tên.\n"
    "3. Chỉ tả thứ NHÌN THẤY (người, vật, hành động, cảnh, màu). KHÔNG dịch âm thanh/lời nói.\n"
    "4. Nếu truy vấn có PHỦ ĐỊNH: bộ mã hoá ảnh KHÔNG hiểu từ phủ định — ĐỪNG đưa khái niệm "
    "BỊ phủ định vào câu, chỉ tả thuộc tính TÍCH CỰC nhìn thấy.\n"
    "5. Trần cứng: TỐI ĐA 55 từ tiếng Anh. Truy vấn dài hơn thì bỏ chi tiết ÍT phân biệt "
    "nhất trước (nền chung chung, cảm xúc), giữ thứ hiếm và cụ thể (chữ đọc được, con số, "
    "màu lạ, vật thể bất thường).\n"
)

_FAITHFUL_DUOI = 'Trả JSON: {"queries": ["..."]}.\nTruy vấn: {query}'


def faithful_en_prompt(co_rule_6: bool = True) -> str:
    """Lời nhắc dịch đầy đủ, có hoặc không có rule 6 (thứ tự đặt chi tiết phân biệt).

    Đối chứng cho phép đo ở `eval/pipeline_test_queries/pin_en_via_relay.py`: ghim bản dịch
    của cả hai bản rồi chấm, để rule 6 là biến DUY NHẤT giữa hai lượt.
    """
    return _FAITHFUL_THAN + (RULE_6 if co_rule_6 else "") + _FAITHFUL_DUOI


# ĐÃ ĐO 20/08, rule 6 TẮT vì nó làm giảm điểm. `eval/do_rule_6.py` trên 17 câu KIS của đề
# p1-groupA, bản dịch ghim vào `dense_en` nên rule 6 là biến duy nhất:
#
#   có rule 6    Final 0.4118 · R@1 4 · R@5 7 · R@20 7 · R@50 7 · R@100 10 · EN p50 33 từ
#   không rule 6 Final 0.4588 · R@1 4 · R@5 8 · R@20 8 · R@50 9 · R@100 10 · EN p50 42 từ
#
# Rule 6 không thắng ở bậc k nào và thua ở ba bậc. Nặng nhất: p1-23 rơi từ hạng 4 xuống mất
# hẳn khỏi 100 dòng; đổi lại chỉ cứu p1-12 vào hạng 94 (ăn mỗi k=100).
#
# ⚠️ CÒN MỘT BIẾN CHƯA TÁCH: rule 6 làm bản dịch NGẮN đi 9 từ (33 vs 42). Nó vừa đổi thứ tự
# vừa nén, mà bảng _FAITHFUL_MIN_WORDS đã đo rằng câu dài thắng câu ngắn ở mọi mức >=16 từ.
# Nên phần thua có thể do NÉN chứ không do THỨ TỰ, và giả thuyết "chi tiết phân biệt nằm nửa
# sau bị trần ~20 token cắt" CHƯA bị bác bỏ — mới chỉ có cách sửa này bị bác bỏ. Muốn hỏi lại
# cho sạch thì phải ghim độ dài hai arm bằng nhau rồi mới đảo thứ tự.
#
# Bed nhỏ (17 câu, gold là bảng soi tay chứ không phải BTC, tol 50 khung), nên đây là DẤU,
# không phải kết luận đóng. Nhưng dấu đang âm, và mặc định phải là cấu hình đã đo tốt hơn.
FAITHFUL_EN_PROMPT = faithful_en_prompt(co_rule_6=False)


# Một câu truy vấn, ba kênh, ba payload khác nhau — xem app/service/expansion/query_facets.py
# cho phép đo dựng nên nó (87% từ mà BM25 đang nhận là từ có mặt khắp kho).
#
# Ô `visual_en` giữ nguyên bốn quy tắc NGHĨA của FAITHFUL_EN_PROMPT vì nó thay chỗ bản dịch
# ấy, không đứng cạnh. Điều DUY NHẤT thêm vào là quy tắc 5: đừng tiêu ngân sách 55 từ vào
# chữ trên màn hình. Đo 2026-08-17: câu sách Mĩ thuật 11 dài 138 token tiếng Việt, và thứ
# bị trần 72 cắt mất là "bìa màu tím, số 11 nằm trong vòng tròn màu vàng" — tức toàn bộ
# phần CLIP nhìn được — trong khi cái tên sách mà CLIP đọc không nổi thì nằm lại.
#
# Ô `onscreen_text` là chỗ dễ hỏng nhất: LLM có xu hướng chép cả câu vào đây, và làm vậy là
# tái tạo đúng thứ nhiễu ta vừa dọn. Nên các quy tắc dưới nói "thà rỗng" ba lần bằng ba cách.
QUERY_FACETS_PROMPT = (
    "Bạn chia một truy vấn tìm video tiếng Việt thành ba phần cho ba công cụ tìm khác nhau.\n"
    "Mỗi công cụ chỉ đọc được một loại bằng chứng, nên đặt sai ô là phí.\n"
    "\n"
    "Ô 1 — visual_en: mô tả THỊ GIÁC bằng TIẾNG ANH cho bộ mã hoá ảnh CLIP.\n"
    "  1. Giữ đúng nghĩa gốc, không bịa thêm thứ không có trong truy vấn.\n"
    "  2. Nếu có ĐỊA DANH, THỰC THỂ VĂN HOÁ, LỄ HỘI hay TÊN RIÊNG Việt Nam mà CLIP khó "
    "hiểu, hãy THAY tên đó bằng MÔ TẢ NGOẠI HÌNH cụ thể (màu sắc, chất liệu, kiến trúc, "
    "trang phục, hình khối) để khớp theo HÌNH DÁNG chứ không theo tên.\n"
    "  3. Chỉ tả thứ NHÌN THẤY. KHÔNG tả âm thanh/lời nói.\n"
    "  4. Nếu có PHỦ ĐỊNH: bộ mã hoá ảnh KHÔNG hiểu từ phủ định — chỉ tả thuộc tính TÍCH "
    "CỰC nhìn thấy.\n"
    "  5. TỐI ĐA 55 từ tiếng Anh. ĐỪNG chép chữ trên màn hình vào ô này (CLIP đọc chữ nhỏ "
    "rất kém, và chữ đã có ô riêng) — hãy tả HÌNH DẠNG của nó: 'a purple book cover with a "
    "number inside a yellow circle'. Dài hơn 55 từ thì bỏ chi tiết ÍT phân biệt nhất trước "
    "(nền chung chung, cảm xúc), giữ thứ hiếm và cụ thể.\n"
    "\n"
    "Ô 2 — onscreen_text: các cụm chữ ĐƯỢC IN TRÊN MÀN HÌNH, giữ nguyên TIẾNG VIỆT.\n"
    "  Chỉ nhận: tiêu đề, biển hiệu, bìa sách, đồ hoạ thể thao, số liệu, tên riêng hiện "
    "thành chữ. Ví dụ: [\"CHẶNG 13\", \"0.4 Km\"] · [\"Mĩ thuật 11\", \"Đồ họa tranh in\"].\n"
    "  TUYỆT ĐỐI KHÔNG đưa vào: từ tả cảnh, màu sắc, quần áo, tư thế, vị trí — 'áo xanh', "
    "'bên trái', 'con đường', 'bầu trời'. Những từ ấy có ở hàng chục nghìn khung, đưa vào "
    "là công cụ tìm mất phương hướng.\n"
    "  Không chắc chữ đó CÓ in trên màn hình hay không → BỎ. Thà trả mảng rỗng còn hơn "
    "đoán: mỗi cụm sai kéo kết quả sang một video khác. Đa số truy vấn KHÔNG có ô này.\n"
    "\n"
    "Ô 3 — spoken: các cụm có khả năng ĐƯỢC NÓI THÀNH TIẾNG trong clip, giữ TIẾNG VIỆT.\n"
    "  Chỉ khi truy vấn nhắc tới lời thoại, lời bình, tên được xướng lên. Cùng luật thà "
    "rỗng như ô 2.\n"
    "\n"
    'Trả JSON: {"visual_en": "...", "onscreen_text": ["..."], "spoken": ["..."]}.\n'
    "Truy vấn: {query}"
)


def use_faithful_en_prompt(query: str, n: int) -> bool:
    """Faithful translation, or the compact one? Pure so the threshold is testable.

    Only at ``n == 1`` — the single-translation fast path, which is what was measured. At
    ``n > 1`` the caller wants DIFFERENT paraphrases to widen recall, and a prompt built to
    preserve every detail faithfully would return n near-identical sentences. That path was
    never measured against this prompt, so it keeps the one it was tuned with.
    """
    return n == 1 and len((query or "").split()) >= _FAITHFUL_MIN_WORDS


def parse_pairwise_verdict(raw: str) -> str:
    """Read the pairwise judge's answer. Returns "A", "B", or "" when it did not answer.

    The empty string is the point of this function. The old parse was
    ``"B" if raw[:1].upper() == "B" else "A"``, which turns every unexpected reply — a
    polite preamble, "Ảnh B", a model that cannot see images at all — into a vote for A.
    Measured 2026-08-10: 6119 battles across the 211-query bed produced zero B and the
    reranker reordered nothing, while /health called the channel healthy. A verdict that
    cannot fail is indistinguishable from a verdict that is never asked.

    Undecided still costs the challenger its battle (the caller keeps retrieval order,
    which is the safe degrade), but it is now COUNTED, so silence is visible.

    Deliberately conservative: a reply that names BOTH letters is undecided, even though
    the verdict is usually the last one. "Ảnh thứ nhất là A và ảnh thứ hai là B" merely
    echoes the prompt's labelling and ends in B, exactly like the real verdict "khung hình
    khớp hơn là B" does — no tail rule separates them. Reading the echo as a challenger
    win would invent reorderings out of noise, and A18 measured what a ranker that shuffles
    on noise costs: it displaces correct rows faster than it promotes them. Losing a real
    verdict to caution costs one battle; inventing one corrupts the ranking.
    """
    s = (raw or "").strip()
    if not s:
        return ""
    bare = s.strip("*_`\"'.: \n\t")
    if len(bare) == 1 and bare.upper() in ("A", "B"):
        return bare.upper()
    seen = set(_AB_TOKEN.findall(s.upper()))
    return seen.pop() if len(seen) == 1 else ""

# Per-request ceiling so a hung/unreachable gateway fails
# OVER to the next tier in seconds instead of blocking the hot path indefinitely.
# Translation/expansion answer in <10s; 30s leaves margin for a slow relay tier.
_LLM_TIMEOUT_S = 30

# --- Circuit breaker: a tier that fails repeatedly is skipped for the REST OF THE ---
# --- PROCESS, not just this call. ----------------------------------------------------
#
# Why this exists (10/08 design review of cc4434e, "vLLM first, relay behind it" for
# local mode): if the exam room is truly offline, every relay tier still eats a full
# _LLM_TIMEOUT_S-bounded timeout on EVERY call, not once — a 4-5 tier text_chain burns
# up to 5x the timeout on EACH of the ~82% of queries that hit the VN->EN bridge. Once
# a tier has failed _TIER_TRIP_THRESHOLD times in a row, later calls skip it outright
# instead of paying that timeout again.
#
# Revised 10/08 after a code review (.fable ban-giao §19) found three real gaps in the
# first cut (e9e8ddb):
#
# 1. Counting EVERY exception let a 429 trip a LIVE tier. MaaS free-tier throttling is
#    a known, already-measured failure mode (rerank arm 09/08: 6.0s -> 123.1s creeping
#    latency from throttling alone) and three throttled calls in a row is not rare with
#    a finite _LLM_TIMEOUT_S. A rate limit / bad request / auth / not-found error says
#    something about THIS request, not that the gateway is unreachable — only a genuine
#    connection/timeout failure should count (see ``_is_tier_dead_error``).
# 2. Keying by ``base_url`` alone tripped an entire gateway when only ONE model on it
#    died — ai-box serves both ``qwen3.7-flash`` (vision) and ``deepseek-v4-flash``
#    (text) behind the same base_url, and a retired model id (this happened for real to
#    ``deepseek-chat`` in July) would 404 the text role and take the vision role down
#    with it. Keyed by ``(base_url, model)`` instead.
# 3. "No cooldown, ever" is correct for an external relay (it does not self-heal) but
#    WRONG for ``localhost``/``127.0.0.1``: the watchdog cell can restart a dead vLLM,
#    and a permanently-tripped local tier would then sit healthy and never receive a
#    request again for the rest of the session — the exact §13.10 trap (vLLM alive,
#    grep -c "POST /v1/chat/completions" stays 0) with a new cause. Only local tiers get
#    a cooldown; once it elapses, the NEXT call is allowed to probe the tier again.
#
# Revised again 10/08 (.fable ban-giao §22) after a second review of the A11-A13 fix
# found the FIXED 90s cooldown pays a recurring cost when a local tier is dead for good
# (not just mid-watchdog-restart): each cooldown expiry reset the streak to 0, so a
# permanently-dead vLLM would eat _TIER_TRIP_THRESHOLD (3) more full-length timeouts
# every 90s, forever — exactly the cost the breaker exists to avoid, just paid in
# installments. Two independent fixes (A15):
#
# 4. After a cooldown expires, prime the streak at ``_TIER_TRIP_THRESHOLD - 1`` instead
#    of 0 — the tier already proved itself dead once, so ONE more failure re-trips it
#    immediately instead of demanding a fresh run of _TIER_TRIP_THRESHOLD failures.
# 5. The cooldown itself DOUBLES each time a retry fails (90s -> 180s -> 360s) and stops
#    granting retries after _LOCAL_TIER_MAX_RETRIES — a tier still dead after that many
#    chances stays tripped like a relay for the rest of the session instead of retrying
#    forever. A real success (see _record_tier_outcome) resets the retry count, so a
#    tier that recovers gets the fast 90s schedule again next time it dies.
_TIER_TRIP_THRESHOLD = 3
_LOCAL_TIER_COOLDOWN_S = 90  # only localhost/127.0.0.1 — a watchdog may have restarted it
_LOCAL_TIER_MAX_RETRIES = 3  # cooldowns: 90s, 180s, 360s, then no more — stays tripped
# A relay used to stay tripped for the whole process. That was deliberate — an offline exam
# room makes every relay probe cost a full _LLM_TIMEOUT_S — but 21/08 showed the other half
# of the trade: the room was ONLINE, four relays tripped on transient connect/timeout errors,
# and VQA stayed dead for the rest of the process (150 vqa_failed, every QA query returning
# zero results). A blip became a session-long outage with nothing on screen to explain it.
# So a relay heals too, on a much slower schedule than a tier we own a watchdog for: worst
# case 3 probes per tier per session, each bounded by _LLM_TIMEOUT_S. Kiên chose this over
# staying dead on 21/08, knowing one of those probes can push a QA request past the 100s
# Cloudflare wall into a 524.
_REMOTE_TIER_COOLDOWN_S = 600  # cooldowns: 10m, 20m, 40m, then stays tripped
_tier_fail_streak: dict[tuple[str, str], int] = {}
_tier_tripped_at: dict[tuple[str, str], float] = {}  # key present == tripped; value == when
_tier_cooldown_retries: dict[tuple[str, str], int] = {}  # how many cooldown retries granted so far
# (base_url, model) -> so luot DA TRA LOI THANH CONG trong tien trinh nay. Chi de bao cao
# xuat xu; khong tier nao bi chan hay uu tien vi con so nay.
_tier_success_count: dict[tuple[str, str], int] = {}


def reset_tier_state() -> None:
    """Xoa sach trang thai tier. Chi dung trong test.

    Gom bon tu dien vao mot cho co chu dich: truoc day test tu xoa tay tung cai, nen them
    mot tu dien thu tu la them mot cho de quen — dung loai cong-kiem-thieu-mot-nhanh."""
    _tier_fail_streak.clear()
    _tier_tripped_at.clear()
    _tier_cooldown_retries.clear()
    _tier_success_count.clear()


def tiers_used() -> dict[tuple[str, str], int]:
    """Cac tier DA THUC SU tra loi trong tien trinh nay, kem so luot."""
    return dict(_tier_success_count)


def last_success_model(base_url: str) -> str | None:
    """Model cua tier tai ``base_url`` da tra loi, hoac None neu chua tier nao tra loi."""
    for (url, model), n in _tier_success_count.items():
        if url == base_url and n:
            return model
    return None


# Base URLs of vLLM tiers WE run. "Local" here means "we own its watchdog, so it heals",
# not "same machine" — that distinction only became visible under the two-Colab layout,
# where vLLM sits behind a real hostname (https://vllm.<domain>/v1). The old substring
# test says False for that host, so the tier gets relay treatment: the 10-minute schedule
# instead of the 90-second one. Session A's watchdog restarting vLLM is routine and takes
# far less than 10 minutes, so session B would answer from relays for most of that window
# while the manifest still names the local model. Item 3 above, new disguise.
_local_base_urls: set[str] = set()


def _local_tier(settings) -> tuple[str, str, str]:
    """The vLLM tier we run, and a note that we run it.

    Every builder goes through here so the note cannot be forgotten at the three
    call sites. The "-" key is the same sentinel ``_kwargs_for`` uses to detect the vLLM
    dialect: vLLM accepts any non-empty token, and no real provider uses that string.

    Tên model KHÔNG còn là ``caption_model`` ghim sẵn: 29/08 bỏ ``--served-model-name``
    khỏi serve_local_vllm.py vì repo đổi liên tục (AWQ/BF16/Qwen3.8/GGUF) mà nhãn ghim
    thì nói dối trong mọi log/manifest. Nên hỏi thẳng server đang phục vụ tên gì
    (``/v1/models``, cache 60s; thất bại cache 20s) rồi gọi đúng tên đó. ``caption_model``
    chỉ còn là SU ĐOÁN khi không hỏi được — server không phục vụ model đó thì request
    404 và failover như mọi tier khác, lần sau hỏi lại. Timeout 2s phẳng: đây là đường
    nóng dựng tier, không được chậm như /health (8s cho tier xa).
    """
    _local_base_urls.add(settings.vision_local_base_url)
    ten = (local_vlm_served_id(settings.vision_local_base_url, timeout=2.0)
           or settings.caption_model)
    return (settings.vision_local_base_url, "-", ten)


def _is_local_tier(base_url: str) -> bool:
    return (base_url in _local_base_urls
            or "localhost" in base_url or "127.0.0.1" in base_url)


def _is_tier_dead_error(exc: Exception) -> bool:
    """True only for a failure shape that means the GATEWAY is unreachable.

    ``APITimeoutError`` is a subclass of ``APIConnectionError`` in the openai SDK, so
    catching the latter covers both. Anything with an HTTP status (429/400/401/404/5xx)
    is deliberately excluded — those are ``APIStatusError`` subclasses, not connection
    failures, and must not count toward tripping a tier that is merely being throttled.
    """
    import openai

    return isinstance(exc, (openai.APIConnectionError, ConnectionError, TimeoutError))


def _tier_is_tripped(base_url: str, model: str) -> bool:
    """Pure read: is ``(base_url, model)`` currently marked tripped? No side effects.

    Deliberately does NOT expire a local tier's cooldown — see ``_maybe_expire_cooldown``.
    A function named "is X" that also mutates state is how a stray diagnostic log line
    (``log.debug("tripped?", v=_tier_is_tripped(u, m))``) would silently reopen a breaker
    just by reading it (.fable ban-giao §22.2).
    """
    return (base_url, model) in _tier_tripped_at


def _maybe_expire_cooldown(base_url: str, model: str) -> None:
    """Side-effecting: if a tier's cooldown has elapsed, clear its trip and prime it for
    exactly ONE retry. Call this before checking ``_tier_is_tripped`` on the hot path
    (``_tier_should_skip`` does); never from a read-only/diagnostic context.

    Both kinds of tier heal, on different clocks: a tier we run has a watchdog that may
    have just restarted it (90s), a relay is far more likely to be dead for a reason we
    cannot fix and each probe costs a real request its timeout budget (10m).
    """
    key = (base_url, model)
    tripped_at = _tier_tripped_at.get(key)
    if tripped_at is None:
        return
    retries_used = _tier_cooldown_retries.get(key, 0)
    if retries_used >= _LOCAL_TIER_MAX_RETRIES:
        return  # exhausted its retries this session — stays tripped for good now
    base_s = _LOCAL_TIER_COOLDOWN_S if _is_local_tier(base_url) else _REMOTE_TIER_COOLDOWN_S
    if (time.monotonic() - tripped_at) < base_s * (2**retries_used):
        return
    del _tier_tripped_at[key]
    _tier_cooldown_retries[key] = retries_used + 1
    # Prime for exactly one retry: if it fails too, one more failure re-trips immediately
    # instead of paying _TIER_TRIP_THRESHOLD full timeouts again to re-learn it is dead.
    _tier_fail_streak[key] = _TIER_TRIP_THRESHOLD - 1
    log.warning(
        "llm_tier_circuit_cooldown_elapsed",
        base_url=base_url, model=model,
        retry=retries_used + 1, next_cooldown_s=base_s * (2 ** (retries_used + 1)),
    )


def _tier_should_skip(base_url: str, model: str) -> bool:
    """True if a call to this tier should be skipped outright (the hot-path check)."""
    _maybe_expire_cooldown(base_url, model)
    return _tier_is_tripped(base_url, model)


def _record_tier_outcome(base_url: str, model: str, ok: bool) -> None:
    """Update ``(base_url, model)``'s consecutive-failure streak; trip it at the threshold.

    A success resets the streak to 0, clears any trip, AND resets the cooldown-retry
    count — this is a breaker for a DEAD tier, not a flaky one, so an occasional failure
    between successes must not accumulate, and a tier that recovers earns the fast 90s
    cooldown schedule again the next time it dies.
    """
    key = (base_url, model)
    if ok:
        # Ghi lai tier NAO DA TRA LOI. Truoc 17/08 danh tinh nay bi vut bo ngay tai day:
        # `_try_chain_sync` chi tra ve `resp`, khong ai doc `resp.model`, nen manifest phai
        # doan bang `chain[0]` — tuc luon khai tier DAU cua cau hinh du tier thu hai moi la
        # thu tra loi. Chinh loi do tung ghim "gemini-3.5-flash-lite" vao moi manifest hang
        # thang sau khi tier ay da bi cat. Bookkeeping thuan, khong doi hanh vi goi.
        _tier_success_count[key] = _tier_success_count.get(key, 0) + 1
        _tier_fail_streak[key] = 0
        _tier_tripped_at.pop(key, None)
        _tier_cooldown_retries.pop(key, None)
        return
    streak = _tier_fail_streak.get(key, 0) + 1
    _tier_fail_streak[key] = streak
    if streak >= _TIER_TRIP_THRESHOLD and key not in _tier_tripped_at:
        _tier_tripped_at[key] = time.monotonic()
        log.error("llm_tier_circuit_open", base_url=base_url, model=model, consecutive_fails=streak)

# Pin output language — qwen3-vl occasionally leaks Chinese glyphs (e.g. 揭幕) into VN
# captions. Appended to caption + VQA prompts. Public: caption workers import it.
VN_ONLY = " CHỈ trả lời bằng tiếng Việt CÓ DẤU, TUYỆT ĐỐI không dùng chữ Hán/Trung."


class VqaResult(NamedTuple):
    """One VQA answer. ``parsed=False`` marks the JSON fallback path (raw text + the
    placeholder 0.5 confidence). Ranking behaviour is unchanged — the flag exists so the
    QA funnel (B2.run) can tell "model was unsure" apart from "model did not answer
    in JSON", which the old flat 0.5 made indistinguishable."""

    answer: str
    confidence: float
    parsed: bool = True


class VisionLLM(Protocol):
    async def caption(self, image_bytes: bytes, prompt: str) -> str: ...
    async def rerank_pairwise(self, image_a: bytes, image_b: bytes, query: str) -> str: ...
    async def vqa(
        self, image_bytes: bytes, question: str, context: str = ""
    ) -> "VqaResult": ...


class TextLLM(Protocol):
    async def expand_query(self, query: str) -> list[str]: ...
    async def expand_query_english(self, query: str, n: int) -> list[str]: ...
    async def expand_query_keywords_vn(self, query: str) -> list[str]: ...
    async def extract_objects(self, query: str) -> list[str]: ...
    async def clean_text(self, raw: str, kind: str) -> str: ...
    async def summarize(self, text: str) -> str: ...
    async def decompose_trake(self, query: str) -> list[dict]: ...


def _plan_tier(settings: Settings, model: str) -> list[tuple[str, str, str]]:
    """Token Plan tier — cloud tier ĐẦU TIÊN (và gần như duy nhất) sau đợn cắt relay 26/08.

    Ba relay ai-box → shopaikey → Qwen MaaS đứng trước Plan bốn tháng vì Plan là tier prepaid
    (~600 token/credit ⇒ ~6M token/tuần) còn relay có free quota. 26/08 chủ dự án cắt cả ba:
    với TEXT chúng chỉ là đường vòng tới cùng một `deepseek-v4-flash` mà DeepSeek direct đã
    phục vụ; với VISION Token Plan tự gánh được (probe 04/08). Giữ relay giữa chừng là giữ
    thêm ba điểm hỏng mà không đổi model trả lời.
    """
    if settings.qwen_plan_api_key and model:
        return [(settings.qwen_plan_base_url, settings.qwen_plan_api_key, model)]
    return []


def _deepseek_tier(settings: Settings) -> list[tuple[str, str, str]]:
    """DeepSeek direct — tier sau Plan: tiền prepaid đã trả thì xài trước, tiền mới tính sau."""
    if settings.deepseek_api_key:
        return [("https://api.deepseek.com/v1", settings.deepseek_api_key, settings.deepseek_text_model)]
    return []


# Endpoint coding-plan DUY NHẤT cho key ZAI (docs.z.ai/devpack/quick-start,
# probe 29/08: 200 text + vision đọc đúng chữ trên ảnh).
_ZAI_BASE_URL_MAC_DINH = "https://api.z.ai/api/coding/paas/v4"
_ZAI_MODEL_MAC_DINH = "glm-5.3-flash"
# Env đọc qua 2 tầng: biến tiến trình CÓ MẶT thì thắng (kể cả rỗng — cho phép test chặn
# tường minh), không có mới đọc .env (máy dev). KHÔNG BAO GIỜ log giá trị trả về.
_ENV_DOC_MOT_LAN: dict[str, str] = {}


def _doc_env(ten: str) -> str:
    if ten in os.environ:
        return os.environ[ten].strip()
    if ten in _ENV_DOC_MOT_LAN:
        return _ENV_DOC_MOT_LAN[ten]
    doc = ""
    p = Path(".env")
    if p.exists():
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            # Chấp nhận "KEY=v" lẫn "KEY = v" và tiền tố export — pydantic-settings chấp nhận
            # cả ba, parser lệch nhau là tier im lặng theo từng máy. Comment cùng dòng KHÔNG
            # cắt (rủi ro cắt nhầm ký tự trong giá trị trích dẫn) — đừng viết comment cạnh key.
            m = re.match(rf"\s*(?:export\s+)?{re.escape(ten)}\s*=\s*(.*)$", line)
            if m:
                doc = m.group(1).strip().strip('"').strip("'")
                break
    _ENV_DOC_MOT_LAN[ten] = doc
    return doc


def _zai_tier() -> list[tuple[str, str, str]]:
    """ZAI (z.ai coding plan) — tier lưới vision thêm 29/08: GLM-5.3-flash đọc được ảnh.

    Key đọc qua ``_doc_env`` (env tiến trình trước, .env sau) thay vì thêm field Settings
    — settings.py đang bị phiên song song giữ uncommitted, và một tier mới phải sống chết
    theo KEY CÓ HAY KHÔNG y như mọi tier khác: không key thì tier không tồn tại, không có
    nửa vời "được khai báo nhưng chết".

    GLM từng bị cắt 30/07 vì "không có key nên tier đó đóng băng chết" — lần này thêm
    kèm key thật và model mới có vision. Chưa có phép đo trên keyframe AIC nên tier này
    là LƯỚI SAU Plan, không đè lên Plan; probe xong đánh giá lại thứ tự.

    Chính tả "tắt thinking": Zhipu nhận ``thinking: {type: disabled}`` của nhánh mặc định
    trong ``_kwargs_for`` (GLM 4.5+ đo 25/07), không cần branch riêng. Probe 29/08 trên
    endpoint coding: ``disabled`` cho reasoning_content rỗng (đƯỢC tôn trọng), ``enabled``
    sinh suy luận thật, vision đọc đúng chữ trên ảnh (200).
    """
    key = _doc_env("ZAI_API_KEY")
    if not key:
        return []
    model = _doc_env("ZAI_VISION_MODEL") or _ZAI_MODEL_MAC_DINH
    base = _doc_env("ZAI_BASE_URL") or _ZAI_BASE_URL_MAC_DINH
    return [(base, key, model)]


def vision_chain(settings: Settings) -> list[tuple[str, str, str]]:
    """Vision providers: vLLM local (nếu local mode) → Qwen Token Plan.

    Từ 26/08 ba relay ai-box/shopaikey/MaaS bị cắt (xem ``_plan_tier``), nên tier cloud duy
    nhất là Token Plan với ``qwen_plan_vision_model``. Trước đó Plan ngồi CUỐI vì có free
    quota phía trước; giờ nó là chỗ dựa chính — hết credit hoặc mất mạng thì chỉ còn DeepSeek
    direct (không nhận ảnh) và vLLM local.

    There is NO paid last-resort tier. Gemini was cut 2026-07-31, so vision CAN hard-fail
    when every tier is down — that is the intended outcome, not an oversight. Anything that
    must not return zero rows on a dead chain has to handle the failure itself.

    Each entry is ``(base_url, api_key, model)``; only entries with a key are kept.

    ``vision_serving_mode='local'`` routes THIS chain to the local vLLM too (added 09/08).
    Before that it honoured only ``caption_chain``, so VQA + pairwise rerank always went out
    to the relays — measured that night: vLLM healthy on :8000, ``VISION_SERVING_MODE=local``
    set, and ``grep -c "POST /v1/chat/completions" vllm.log`` = **0**. QA stayed 38-44s
    because it was never the local model answering.

    The role split of 23/07 (VQA on the small fast vision ids, caption on qwen3-vl-30b-a3b)
    CANNOT survive local mode: one A100 serves exactly one model. So local mode collapses
    both roles onto ``caption_model``. That is a physical constraint, not a preference — and
    it is a QUALITY change, not just a latency one, so measure VQA answers before trusting it.

    Local mode puts vLLM FIRST but keeps a cloud tier BEHIND it — unlike ``caption_chain``,
    which fails loud. The two roles want opposite things:

    ``VISION_SERVING_MODE`` is written by the notebook at cell 7, BEFORE cell 10 knows whether
    vLLM actually came up. On 09/08 vLLM died at boot. With a single no-fallback local tier
    that combination is silent and expensive: ``vision()`` still constructs (the chain is not
    empty, so the ``except`` in ``qa_controller`` never fires), every VQA call then fails on a
    dead :8000, ``answers`` comes back empty, and ``if not hits: return []`` hands back ZERO
    rows — 10% of the exam scored 0. A cloud tier behind the local one turns that crash into
    a slow-but-correct answer instead.
    """
    plan = _plan_tier(settings, settings.qwen_plan_vision_model) + _zai_tier()
    if (settings.vision_serving_mode or "api").lower() == "local":
        return [_local_tier(settings)] + plan
    return plan


def caption_chain(settings: Settings) -> list[tuple[str, str, str]]:
    """Caption / video-query VLM chain — ``qwen3-vl-30b-a3b`` local, Token Plan khi api.

    Split from ``vision_chain`` (decision 23/07): caption wants the bigger model while VQA
    wants the fast one. Sau đợn cắt relay 26/08, api mode chỉ còn Tier Plan với
    ``qwen_plan_vision_model`` (Plan không có id `qwen3-vl-*`; qwen3.6-flash ĐO đọc được
    ticker VN 4/4 — probe 04/08) — vai trò "caption trên 30b" chỉ còn nghĩa ở local mode,
    nơi vLLM phục vụ đúng ``caption_model``.

      * ``api``   → Token Plan (cần internet). Rỗng nếu không có plan key thì degrade về
                    ``vision_chain`` — caption không được chết vì thiếu key.
      * ``local`` → vLLM trên A100 (on-site final; stable p90). Single tier, no fallback
                    — local means internet may be absent, so failing loud is correct.

    Each entry is ``(base_url, api_key, model)``; the local tier uses a placeholder key
    ("-") since vLLM accepts any non-empty token.
    """
    if (settings.vision_serving_mode or "api").lower() == "local":
        return [_local_tier(settings)]
    return (_plan_tier(settings, settings.qwen_plan_vision_model) + _zai_tier()) or vision_chain(settings)


# --- Text chain: (base_url, key, model) triples, same shape as the vision chain so ---
# --- ``_try_chain_sync`` serves both. ------------------------------------------------

def text_chain(settings: Settings) -> list[tuple[str, str, str]]:
    """Text chain: Token Plan → DeepSeek direct (→ vLLM local đứng CUỐI trong local mode).

    Cắt relay 26/08: trước đó ba relay ai-box/shopaikey/MaaS chạy cùng ``deepseek-v4-flash``
    (verify 30/07) trước khi chạm Plan (bản dated ``-0731``) rồi DeepSeek direct. Ba tầng
    giữa đó không đổi model trả lời — chỉ thêm độ trễ và ba điểm hỏng — nên chủ dự án bỏ cả
    ba. Hệ quả giá: cầu VN→EN (~82% đề) giờ ăn credit prepaid của Plan trước, DeepSeek direct
    (tính tiền theo call) chỉ gánh khi Plan chết.

    Plan vẫn ngồi TRƯỚC DeepSeek direct dù cả hai đều tính tiền: credit Plan là tiền ĐÃ TRẢ
    (prepaid ~6M token/tuần), xài trước thì phần DeepSeek direct càng ít hoá đơn mới.

    Returns ``[]`` when nothing is configured, which the clients turn into a loud ValueError
    rather than a silent no-op — a text chain that resolves to nothing kills the VN→EN bridge,
    and that failure must not be quiet (it was, in July).

    ``vision_serving_mode='local'`` appends the local vLLM tier LAST (10/08, đảo thứ tự
    18/08). Đo trên engine sống, cùng bed 37 đề, chỉ khác văn bản câu hỏi:

        arm                     p50      KIS diem (33 cau gold sach)
        cau dich tren vLLM   10.0 s              0.4538
        EN dong bang (relay)  0.65 s              0.5077

    Chín rưỡi giây trung vị VÀ 0,054 điểm KIS, để dịch trên chiếc A100 đã bận phục vụ VLM —
    ba đề vượt mốc ~100 s của Cloudflare rồi ăn 0. Nên text luôn cloud-trước, vLLM là lưới
    cuối. Mất mạng thật thì cloud từ chối kết nối ngay chứ không treo, nên rơi xuống tier
    vLLM chỉ tốn vài socket hỏng.

    Tier local CUỐI vẫn bắt đúng hai cái bẫy im lặng đã xảy ra (09/08 vLLM chết lúc boot,
    cell 7 ghi switch TRƯỚC khi cell 10 biết): không có nó thì bridge chết cho ~82% đề sau
    mỗi đợt `query_expansion_en_failed warning only`, query VN chưa dịch đi thẳng vào
    PE-Core và recall sụp mà không một dòng lỗi.
    """
    cloud = _plan_tier(settings, settings.qwen_plan_text_model) + _deepseek_tier(settings)
    if (settings.vision_serving_mode or "api").lower() == "local":
        return cloud + [_local_tier(settings)]
    return cloud


def _expansion_chain(settings: Settings) -> list[tuple[str, str, str]]:
    """Chuỗi cho expansion — ĐẢO của ``text_chain``: DeepSeek direct TRƯỚC, Plan làm lưới.

    Phần dịch (cầu VN→EN nuôi ~82% đề KIS) là call LLM nhạy độ trễ nhất trên đường nóng:
    DeepSeek v4-flash direct đo 1,5s/câu; Plan là bản dated cùng model nhưng đi qua gateway
    prepaid vốn vọt p90 khi throttle, mà mỗi truy vấn phải trả giá đó trước khi được encode.
    Quyết định owner 29/08: dịch đi thẳng DeepSeek. Plan vẫn nằm SAU — mất key/mất mạng
    DeepSeek thì cầu vẫn sống bằng Plan, rồi vLLM local cuối cùng trong local mode, đúng
    ba tầng của ``text_chain`` chỉ đảo thứ tự hai tầng cloud.

    ``expansion_model`` pin (nếu có) vẫn thắng trong ``text_for_expansion`` như cũ.
    """
    cloud = _deepseek_tier(settings) + _plan_tier(settings, settings.qwen_plan_text_model)
    if (settings.vision_serving_mode or "api").lower() == "local":
        return cloud + [_local_tier(settings)]
    return cloud


def single_model_chain(settings: Settings, model: str) -> list[tuple[str, str, str]]:
    """One-model override chain (no fallback), provider routed by name.

    An explicit ``provider:model`` prefix selects the gateway — ``plan:`` / ``deepseek:`` /
    ``zai:`` (29/08). ``gemini:`` bị từ chối (owner cắt nhà cung cấp trả-tien-theo-call duy nhất 31/07);
    ``maas:`` / ``aibox:`` / ``shopaikey:`` bị từ chối như nhau từ 26/08 khi ba relay đó
    rời mọi chuỗi mặc định. Cả nhóm giá trị này trả ``[]`` để cấu hình cũ báo lỗi to, không
    phải lặng lẽ gọi một gateway không còn được định tuyến.

    Without a prefix only ``deepseek*`` resolves; any other bare name returns ``[]`` so the
    caller fails loudly instead of silently reaching a gateway that was never intended.
    Used when ``expansion_model`` pins a single model instead of the full chain.
    """
    provider, sep, bare = model.partition(":")
    if sep:
        model = bare
        if provider == "plan":
            k = settings.qwen_plan_api_key
            return [(settings.qwen_plan_base_url, k, model)] if k else []
        if provider == "deepseek":
            k = settings.deepseek_api_key
            return [("https://api.deepseek.com/v1", k, model)] if k else []
        if provider == "zai":
            # 29/08: ZAI quay lại chuỗi qua _zai_tier (env) — pin theo cùng cơ chế mọi nhà
            # cung cấp khác, vd qa_strong_model = "zai:glm-5.3-flash" cho lượt ghim một khung.
            z = _zai_tier()
            return [(z[0][0], z[0][1], model)] if z else []
        # gemini: (31/07) va maas:/aibox:/shopaikey: (26/08) — nhà cung cấp đã cắt. `return []`
        # -> caller thấy chuỗi rỗng và báo lỗi to, thay vì lặng lẽ gọi nhà cung cấp tính tiền
        # theo tài liệu cũ.
        return []
    if model.lower().startswith("deepseek"):
        key = settings.deepseek_api_key
        return [("https://api.deepseek.com/v1", key, model)] if key else []
    return []


_GEMINI_HOST = "generativelanguage.googleapis.com"
_PLAN_HOST = "token-plan."
# Tang vLLM duoc nhan ra bang KHOA, khong bang host. Ba cho dung tang do (vision_chain,
# caption_chain, text_chain) deu dat khoa "-" vi vLLM nhan bat ky token khac rong nao, va
# khong nha cung cap that nao dung chuoi ay. Ban dau cho nay khop "//localhost" — dung cho
# den khi vLLM chuyen sang mot phien Colab khac va ra sau tunnel: luc do host la ten mien
# that, nhanh nay ngung khop, app quay ve gui chinh ta cua relay, va thinking bat lai AM
# THAM (khong loi, chi cham gap 3 lan va `ans_ok` an phai khoi suy luan). Khoa thi khong doi
# du vLLM nam o dau.
_LOCAL_KEY = "-"


def _kwargs_for(base_url: str, key: str, create_kwargs: dict) -> dict:
    """Per-tier kwargs: each gateway spells "stop thinking" differently.

    Gemini's OpenAI-compat layer 400s on BOTH thinking spellings (probed 2026-07-26), while
    every relay tier needs it — measured 2026-07-30, disabling thinking on ai-box cut caption
    output from 1480 to 33 tokens (45x) and halved latency with NO loss of accuracy (4/4
    on-screen anchors read correctly either way). Since the chain is now cost-ordered and
    MIXED, one blanket extra_body would make the cheap tiers expensive or the last tier fail.

    Token Plan is a DashScope endpoint and answers to ``enable_thinking`` only — the
    ``thinking: {type: disabled}`` spelling the relays take is silently ignored there. Left
    untranslated, the prepaid tier would reason on every call: measured 2026-08-04, thinking
    on costs 119-885 output tokens against 12 for the same answer, so the tier we reach only
    when everything else is down would also be the one that burns credits fastest.

    The local vLLM takes a THIRD spelling. ``thinking: {type: disabled}`` is not in its
    OpenAI schema, so it lands in the unknown-field bucket and is dropped with a log line:
    the request looks right and the model reasons anyway. vLLM honours
    ``chat_template_kwargs: {"enable_thinking": false}``, and a request-level value beats the
    server's ``--default-chat-template-kwargs`` — which matters because only the v2 notebook
    passes ``--no-thinking``; the ship notebook does not, so without this branch the app has
    NO way to stop a thinking model served locally. Measured 17/08 on Qwen3.8-27B: thinking
    on costs 142s per QA query against 43s, and with no ``--reasoning-parser`` the reasoning
    lands in ``content``, where ``ans_ok`` substring-matches it into a falsely high score.
    Unconditional on purpose: since 29/08 the launcher serves WHATEVER repo it is pointed
    at under that repo's own name (``--served-model-name`` was removed — repos swap
    constantly), so "is this a thinking model?" cannot be answered here. Safe on
    non-thinking repos: a template that never declares ``enable_thinking`` has the kwarg
    filtered out by vLLM's ``resolve_chat_template_kwargs``.
    """
    extra = create_kwargs.get("extra_body")
    if not extra or "thinking" not in extra:
        return create_kwargs
    # 29/08: dịch CẢ HAI chiều. `disabled` là đường ship (caption/rerank/VQA mặc định);
    # `enabled` chỉ xuất hiện khi qa_thinking bật cho VQA. Một bảng chính tả, hai giá trị —
    # sai tách hai hàm là ngày thêm gateway sẽ nhớ sửa một quên một. `tat` = yêu cầu TẮT.
    tat = extra["thinking"].get("type") == "disabled" if isinstance(extra["thinking"], dict) else True
    if key == _LOCAL_KEY:
        swapped = {k: v for k, v in extra.items() if k != "thinking"}
        swapped["chat_template_kwargs"] = {"enable_thinking": not tat}
        return {**create_kwargs, "extra_body": swapped}
    if _PLAN_HOST in base_url:
        swapped = {k: v for k, v in extra.items() if k != "thinking"}
        swapped["enable_thinking"] = not tat
        return {**create_kwargs, "extra_body": swapped}
    if _GEMINI_HOST in base_url:
        trimmed = {k: v for k, v in extra.items() if k != "thinking"}
        return {**create_kwargs, "extra_body": trimmed or None}
    if "api.z.ai" in base_url and not tat:
        # docs.z.ai/devpack — Effort mapping: reasoning_effort "medium"/"high" auto-convert
        # sang mức HIGH; ngược lại thinking.type enabled KHÔNG kèm effort rơi vào default
        # MAX. qa_thinking chọn "High" (owner 29/08) nên gửi effort tường minh. Chiều disabled
        # giữ nguyên type:disabled — theo docs nó map sang LOW, là SÀN thấp nhất của endpoint
        # (vẫn "lightweight thinking"): chi phí caption/rerank trên tier này đã tính sẵn.
        swapped = {k: v for k, v in extra.items() if k != "thinking"}
        swapped["reasoning_effort"] = "high"
        return {**create_kwargs, "extra_body": swapped}
    return create_kwargs


_NINE_ROUTER_LOCAL_FALLBACK = "http://localhost:20128/v1"


def _nine_router_pairs(s) -> list[tuple[str, str, str]]:
    """Tách NINE_ROUTER_BASE_URL / NINE_ROUTER_MODEL thành các tier (url, key, model).

    Cả hai biến nhận DANH SÁCH phân tách bằng dấu phẩy (owner 03/09: 9router chính đi
    tunnel Cloudflare — máy gốc ngủ là tunnel 530 — nên cần endpoint dự bị nối thêm).
    Ghép theo thứ tự index; bên nào ngắn hơn thì lặp phần tử CUỐI của nó để phủ hết bên
    dài, nên 1 URL + N model = cùng URL thử lần lượt từng model, N URL + 1 model = mọi
    URL dùng chung model. Trống URL thì trả [] (client sẽ báo "no text tier configured"
    thay vì gửi tới base_url rỗng).

    Với chuỗi THUẦN REMOTE (chưa có URL localhost nào), tự gắn thêm tier cuối
    http://localhost:20128 — gateway cùng máy với server. Trên VM Colab port đó không ai
    nghe → connection refused tức thì, circuit breaker bỏ qua sau vài lần — vô hại.
    Chuỗi CÓ SẴN localhost = chủ ý local-only của người cấu hình → không gắn thêm.
    """
    urls = [u.strip() for u in (s.nine_router_base_url or "").split(",") if u.strip()]
    models = [m.strip() for m in (s.nine_router_model or "").split(",") if m.strip()]
    if not urls or not models:
        return []
    if len(urls) > len(models):
        models = models + [models[-1]] * (len(urls) - len(models))
    if len(models) > len(urls):
        urls = urls + [urls[-1]] * (len(models) - len(urls))
    pairs = [(url, s.nine_router_key, model) for url, model in zip(urls, models)]
    if pairs and not any(_is_local_tier(u) for u, _, _ in pairs):
        pairs.append((_NINE_ROUTER_LOCAL_FALLBACK, s.nine_router_key, pairs[-1][2]))
    return pairs


def _try_chain_sync(chain: list[tuple[str, str, str]], **create_kwargs):
    """chat.completions.create across (url, key, model) tiers; first success wins.

    Tiers tripped by the circuit breaker (see ``_record_tier_outcome``) are skipped
    without a network attempt.
    """
    from openai import OpenAI

    last_err: Exception | None = None
    skipped_all_tripped = bool(chain)
    for base_url, key, model in chain:
        if _tier_should_skip(base_url, model):
            continue
        skipped_all_tripped = False
        try:
            client = OpenAI(api_key=key, base_url=base_url, timeout=_LLM_TIMEOUT_S)
            # stream=False tường minh: một số gateway tự-backed mặc định stream SSE khi
            # thiếu field, làm parser JSON of client gãy. Với endpoint đúng chuẩn OpenAI
            # đây là giá trị mặc định nên vô hại.
            resp = client.chat.completions.create(
                model=model, stream=False, **_kwargs_for(base_url, key, create_kwargs)
            )
            _record_tier_outcome(base_url, model, True)
            return resp
        except Exception as exc:  # noqa: BLE001 — fall through to the next tier
            if _is_tier_dead_error(exc):
                _record_tier_outcome(base_url, model, False)
            last_err = exc
    if skipped_all_tripped:
        raise RuntimeError(f"all {len(chain)} tier(s) circuit-open this session (see llm_tier_circuit_open logs)")
    raise last_err or RuntimeError("no text tier configured")


async def _try_chain_async(chain: list[tuple[str, str, str]], **create_kwargs):
    from openai import AsyncOpenAI

    last_err: Exception | None = None
    skipped_all_tripped = bool(chain)
    for base_url, key, model in chain:
        if _tier_should_skip(base_url, model):
            continue
        skipped_all_tripped = False
        try:
            client = AsyncOpenAI(api_key=key, base_url=base_url, timeout=_LLM_TIMEOUT_S)
            # stream=False tường minh — xem lý do ở bản sync bên trên.
            resp = await client.chat.completions.create(
                model=model, stream=False, **_kwargs_for(base_url, key, create_kwargs)
            )
            _record_tier_outcome(base_url, model, True)
            return resp
        except Exception as exc:  # noqa: BLE001
            if _is_tier_dead_error(exc):
                _record_tier_outcome(base_url, model, False)
            last_err = exc
    if skipped_all_tripped:
        raise RuntimeError(f"all {len(chain)} tier(s) circuit-open this session (see llm_tier_circuit_open logs)")
    raise last_err or RuntimeError("no text tier configured")


def bo_doan_suy_nghi(raw: str) -> str:
    """Cat doan thinking con sot lai trong cau tra loi VLM.

    `_NO_THINKING` KHONG duoc moi tang ton trong: do 2026-08-23 tren ai-box/qwen3.7-flash,
    request CO ANH van tra ve `'</think>Mau den.'` hoac ca mot doan suy luan roi `</think>`
    roi moi toi cau tra loi, trong khi request KHONG anh thi sach. Lech mot chieu nhu vay
    lam moi phep so khop chuoi bi ban DUNG O NHANH CO ANH — mot cong chan doc bang chuoi se
    ket luan nguoc han su that.

    Cat tu sau `</think>` CUOI CUNG. Khong co the thi tra nguyen van.
    """
    i = raw.rfind("</think>")
    return raw[i + len("</think>"):].strip() if i != -1 else raw


def _b64_data_url(image_bytes: bytes) -> str:
    import base64

    return "data:image/jpeg;base64," + base64.b64encode(image_bytes).decode("ascii")


_LUOI_VLM: "concurrent.futures.ThreadPoolExecutor | None" = None


def _luoi_vlm() -> "concurrent.futures.ThreadPoolExecutor":
    """Executor RIÊNG cho lời gọi VLM sync (chat/pairwise/VQA).

    Vì sao không dùng asyncio.to_thread: pool mặc định chỉ ~10 thread (cpu+4 — máy này
    6 nhân) mà QA thả tới `vlm_max_concurrency` lời gọi, MỖI cái giữ thread suốt quá
    trình sinh chữ (chục giây). Pool cạn thì mọi to_thread khác — gồm cả /health chạm
    ES/CUDA — phải xếp hàng: /health vượt 6s của frontend hai nhịp liên tiếp và chip
    "Trạng thái API" đỏ y hệt "mất kết nối" trong khi server vẫn sống, QA xong là xanh
    trở lại. Pool riêng giữ các lời gọi dài ở một chỗ; thread chờ HTTP là rẻ.
    """
    global _LUOI_VLM
    if _LUOI_VLM is None:
        import concurrent.futures

        _LUOI_VLM = concurrent.futures.ThreadPoolExecutor(max_workers=16, thread_name_prefix="vlm")
    return _LUOI_VLM


class VisionClient:
    """OpenAI-compatible VLM client (caption / pairwise rerank / VQA) over a
    ``(base_url, key, model)`` fallback chain, ordered cheapest-first."""

    # Reasoning tokens are pure cost on a captioning/VQA job: measured 2026-07-30 on a real
    # keyframe, disabling thinking took ai-box output from 1480 to 33 tokens and 9.1s to 4.9s
    # while still reading all four on-screen anchors correctly. Stripped per-tier for Gemini,
    # which rejects the field — see _kwargs_for.
    _NO_THINKING = {"thinking": {"type": "disabled"}}
    # 29/08 công tắc qa_thinking: CHỈ vqa() được phép cầm body này (caption + rerank giữ
    # _NO_THINKING vĩnh viễn — đã đo là phí thuần túy trên caption). Mặc định False vì giá
    # là thật (QA chain từng 38-44s); chỉ bật sau khi A/B bed QA thật tăng tỉ lệ đúng.
    _THINKING = {"thinking": {"type": "enabled"}}

    def __init__(self, chain: list[tuple[str, str, str]], anh_max_px: int = 0,
                 qa_thinking: bool = False) -> None:
        if not chain:
            raise ValueError(
                "VisionClient needs a VLM key — set QWEN_PLAN_API_KEY in .env, "
                "hoặc VISION_SERVING_MODE=local de chay vLLM khong can key."
            )
        self.chain = chain
        self._anh_max_px = anh_max_px
        self._qa_thinking = qa_thinking

    async def _vision_chat(self, prompt: str, *images: bytes,
                           extra_body: dict | None = None) -> str:
        import asyncio

        def _call() -> str:
            # Thu nho anh (giai nen + resize) o day, TRONG luong chay trong to_thread —
            # lam viec nay ngoai _call se chen event loop.
            from app.core.thu_nho_anh import thu_nho_jpeg

            content: list[dict] = [{"type": "text", "text": prompt}]
            for img in images:
                small = thu_nho_jpeg(img, self._anh_max_px)
                content.append({"type": "image_url", "image_url": {"url": _b64_data_url(small)}})

            resp = _try_chain_sync(
                self.chain,
                messages=[{"role": "user", "content": content}],
                extra_body=extra_body if extra_body is not None else self._NO_THINKING,
                # Without this the provider default (~0.7) applies and the same frame answers
                # differently every run: measured 2026-08-05 on the nine BTC QA queries, the
                # rank-1 answer changed in 3 of 6 between two runs of an IDENTICAL config, and
                # flipped back on the third ('An Giang' -> 'Cà Mau' -> 'An Giang'). Every QA A/B
                # was being read against a coin flip. The text path already takes an explicit
                # temperature; this one never did.
                temperature=0,
            )
            return bo_doan_suy_nghi(resp.choices[0].message.content or "")

        return await asyncio.get_running_loop().run_in_executor(_luoi_vlm(), _call)

    async def caption(self, image_bytes: bytes, prompt: str) -> str:
        return await self._vision_chat(prompt, image_bytes)

    async def rerank_pairwise(self, image_a: bytes, image_b: bytes, query: str) -> str:
        prompt = (
            f"Truy vấn: \"{query}\".\nẢnh thứ nhất là A, ảnh thứ hai là B. "
            "Khung hình nào KHỚP truy vấn hơn? Chỉ trả về đúng một ký tự: A hoặc B."
        )
        raw = (await self._vision_chat(prompt, image_a, image_b)).strip()
        return parse_pairwise_verdict(raw)

    async def vqa(self, image_bytes: bytes, question: str, context: str = "") -> tuple[str, float]:
        import json

        # The frame alone often cannot answer: the fact is written on a neighbouring frame, or
        # spoken rather than shown. `context` carries the OCR/ASR/caption text we already
        # extracted around this frame — measured 2026-08-05, it answers three of the five BTC
        # QA queries, and a blind control (question with no context) answers only one.
        grounding = (
            f"Văn bản trích xuất từ chính đoạn video này (chữ trên màn hình, lời nói, mô tả cảnh):\n"
            f"{context}\n\nƯu tiên trả lời dựa trên văn bản trên và khung hình.\n\n"
            if context else ""
        )
        prompt = (
            grounding
            + f"Nhìn khung hình và trả lời ngắn gọn câu hỏi tiếng Việt: \"{question}\".\n"
            # A wrong answer scores exactly what an empty one does — video, frame and answer must
            # all be right on the same row for any credit — so refusing is a pure loss. Guess.
            "Luôn đưa ra câu trả lời tốt nhất; TUYỆT ĐỐI không trả lời rằng không xác định được. "
            "Nếu văn bản và khung hình không đủ, hãy đoán theo hiểu biết của bạn và hạ confidence.\n"
            'Trả JSON: {"answer": "<câu trả lời ngắn>", "confidence": <0..1>}.' + VN_ONLY
        )
        # Nhiệm vụ duy nhất được phép bật thinking (qa_thinking=True): đáp án QAS có những
        # câu suy luận nhiều bước. Caption/rerank gọi _vision_chat không extra_body → tắt.
        body = self._THINKING if self._qa_thinking else self._NO_THINKING
        raw = await self._vision_chat(prompt, image_bytes, extra_body=body)
        try:
            start, end = raw.find("{"), raw.rfind("}")
            data = json.loads(raw[start : end + 1]) if start != -1 and end != -1 else {}
            answer = str(data.get("answer", "")).strip()
            confidence = float(data.get("confidence", 0.5))
            return VqaResult(answer, max(0.0, min(1.0, confidence)), parsed=True)
        except (json.JSONDecodeError, ValueError, TypeError):
            # Keep the 0.5 so ranking is byte-identical to before; only the flag differs.
            return VqaResult(raw.strip(), 0.5, parsed=False)


class OpenAICompatTextClient:
    """OpenAI-compatible text client over a ``(base_url, key, model)`` fallback chain.

    The chain encodes the provider order and each tier may carry a DIFFERENT model id
    (``text_chain`` is DeepSeek-only; ``single_model_chain`` can address a relay such as
    ai-box or Qwen MaaS). First success wins; the per-request timeout bounds a slow/hung
    gateway so it fails over instead of blocking the hot path.
    """

    def __init__(self, chain: list[tuple[str, str, str]], label: str = "text") -> None:
        if not chain:
            raise ValueError(f"{label} client requires at least one API key in .env.")
        self.chain = chain
        self.label = label
        # Gemini's OpenAI-compat layer rejects BOTH thinking spellings with a 400 (probed
        # 2026-07-26), so a chain that is only Gemini must send no thinking field at all —
        # flash-lite emits no reasoning tokens by default, so nothing is lost.
        if all("generativelanguage.googleapis.com" in url for url, _, _ in chain):
            self._NO_THINKING = {}

    @staticmethod
    def _parse_json_list(content: str, key: str) -> list[str]:
        import json

        # Gemini/9router bọc JSON trong ```json fences dù response_format=json_object đã
        # gửi (probe 30/08) — bóc fence trước khi parse, nếu không tier cháy oan với
        # nội dung đúng.
        text = re.sub(r"^\s*```[a-zA-Z]*\s*|\s*```\s*$", "", str(content or ""))
        try:
            data = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return []
        items = data.get(key, []) if isinstance(data, dict) else data
        if not isinstance(items, list):
            return []
        return [str(x).strip() for x in items if str(x).strip()]

    # Thinking OFF for every JSON task on the retrieval hot path. The deepseek-v4 tier is a
    # reasoning model (unlike the retired deepseek-chat): left on, it burned ~107 hidden
    # reasoning tokens to emit an 18-token translation, and the query cost 1.8s instead of
    # 0.8s — with a long tail (measured 6-137s inside the engine) that dominated eval wall
    # clock. Probed 2026-07-25: this exact spelling is the only one accepted (reasoning_effort
    # 400s, enable_thinking is ignored); output quality held or improved on translate. Both
    # providers in the chain took thinking.type. (That probe covered DeepSeek v4 and GLM 4.5+;
    # GLM was removed 2026-07-30 — see the module header — so only the DeepSeek half of that
    # result still describes a live tier. Kept because the spelling is still what we send.)
    _NO_THINKING = {"thinking": {"type": "disabled"}}

    async def _json_chat(self, prompt: str, temperature: float):
        return await _try_chain_async(
            self.chain,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            response_format={"type": "json_object"},
            extra_body=self._NO_THINKING,
            timeout=45,
        )

    async def expand_query(self, query: str) -> list[str]:
        prompt = (
            "Bạn là trợ lý truy vấn video tiếng Việt. Cho truy vấn sau, hãy tạo "
            "tối đa 3 cách diễn đạt lại / phân rã ngắn gọn, giữ nguyên ý nghĩa, "
            "giúp tìm kiếm keyframe tốt hơn. Trả JSON: {\"queries\": [\"...\"]}.\n"
            f"Truy vấn: {query}"
        )
        resp = await self._json_chat(prompt, 0.3)
        return self._parse_json_list(resp.choices[0].message.content, "queries")

    async def extract_query_facets(self, query: str) -> dict:
        """VN query → ``{visual_en, onscreen_text, spoken}``; ``{}`` on a malformed reply.

        Replaces the ``expand_query_english`` call rather than adding one: the same round
        trip now also returns the lexical payloads, so routing costs no extra latency.
        Returns the raw dict — ``query_facets.parse_facets`` owns validation, which keeps
        the shape rules testable without an LLM.
        """
        import json

        resp = await self._json_chat(QUERY_FACETS_PROMPT.replace("{query}", query), 0.0)
        try:
            data = json.loads(resp.choices[0].message.content or "{}")
        except (json.JSONDecodeError, TypeError):
            return {}
        return data if isinstance(data, dict) else {}

    async def expand_query_english(self, query: str, n: int) -> list[str]:
        """VN query → up to ``n`` concise ENGLISH visual phrases (RAG-fusion).

        The visual encoder (PE-Core/CLIP) is English-centric, so this both
        translates and broadens: same meaning, different wording (synonyms,
        reordering) to widen recall. Returns [] on malformed reply.

        Two prompts, picked by ``use_faithful_en_prompt``: a long query on the single
        translation path gets FAITHFUL_EN_PROMPT, everything else gets the compact one
        below. The compact prompt asks for "≈8-12 words" and the model answers with 7 to 89
        (median 36 from a median 54-word query) — it was compressing, and nobody chose the
        ratio it happened to land on. See the per-bucket measurement at _FAITHFUL_MIN_WORDS.

        Sync demo twin (keep prompt in sync): eval/e2e/clip_search_core.py::
        expand_queries_english.
        """
        n = max(1, n)
        if use_faithful_en_prompt(query, n):
            resp = await self._json_chat(FAITHFUL_EN_PROMPT.replace("{query}", query), 0.0)
            return self._parse_json_list(resp.choices[0].message.content, "queries")[:1]
        prompt = (
            "Bạn dịch & mở rộng truy vấn tìm video cho bộ mã hoá ảnh CLIP (thiên tiếng Anh). "
            f"Cho truy vấn tiếng Việt, tạo CHÍNH XÁC {n} câu mô tả thị giác bằng TIẾNG ANH, "
            "mỗi câu ≈8-12 từ CỤ THỂ (mô tả rõ recall tốt hơn cụt).\n"
            "QUY TẮC:\n"
            "1. Câu ĐẦU TIÊN: dịch SÁT nghĩa sang tiếng Anh, giữ nguyên ý (không bịa thêm).\n"
            "2. Các câu sau: cùng nghĩa nhưng KHÁC cách tả (đồng nghĩa, đổi góc nhìn) để mở rộng recall.\n"
            "3. QUAN TRỌNG — nếu truy vấn có ĐỊA DANH, THỰC THỂ VĂN HOÁ, LỄ HỘI hay TÊN RIÊNG Việt Nam "
            "mà CLIP khó hiểu, hãy THAY tên đó bằng MÔ TẢ NGOẠI HÌNH cụ thể (màu sắc, chất liệu, kiến trúc, "
            "trang phục, hình khối) để khớp theo HÌNH DÁNG chứ không theo tên. Ví dụ:\n"
            "   'lân sư tử vàng' → 'golden ornate lion-dance costume, large decorated lion head, festival performers'\n"
            "   'Nhà thờ Đức Bà' → 'cathedral with twin square gothic bell towers, red brick facade'\n"
            "4. Chỉ tả thứ NHÌN THẤY (người, vật, hành động, cảnh, màu). KHÔNG dịch âm thanh/lời nói.\n"
            "5. Nếu truy vấn có PHỦ ĐỊNH (không/chẳng/đừng/thiếu/no/not/without): bộ mã hoá ảnh KHÔNG "
            "hiểu từ phủ định — ĐỪNG đưa khái niệm BỊ phủ định vào câu, chỉ tả thuộc tính TÍCH CỰC "
            "nhìn thấy. VD 'phụ nữ KHÔNG mặc áo dài' → 'woman in modern casual clothes'.\n"
            'Trả JSON: {"queries": ["...", "..."]}.\n'
            f"Truy vấn: {query}"
        )
        # Sampling temperature only earns its keep when there are variants #2..n to make
        # DIFFERENT. At n=1 the caller keeps just sentence #1, which rule #1 pins to a faithful
        # translation — so temperature bought nothing and cost accuracy: measured 2026-07-26 over
        # 61 BTC queries, 0.4 left only 1/61 translations stable across draws and moved the run
        # mean with sd 0.0193 (spread 0.0492), swamping every channel-level effect we try to
        # measure. At 0.0: 40/61 stable, spread 0.0033. Keep 0.4 for n>1, which needs the spread.
        resp = await self._json_chat(prompt, 0.0 if n == 1 else 0.4)
        return self._parse_json_list(resp.choices[0].message.content, "queries")[:n]

    async def expand_query_keywords_vn(self, query: str) -> list[str]:
        """VN query → surface forms likely to be WRITTEN on screen or SPOKEN in the clip.

        The mirror image of ``expand_query_english``. That one translates AWAY from Vietnamese
        so the English-centric visual encoder can work; this one goes the other way and mines
        the model's world knowledge for the Vietnamese (and on-screen Latin) strings the
        OCR/ASR channels actually contain.

        Why it has to exist: measured 2026-07-30 over 75 BTC queries, the gold frame shares
        ZERO tokens with its query in 49 of them. The query describes content ("phóng tàu vũ
        trụ tư nhân, 4 phi hành gia áo đen"); the pixels carry a name ("MISSION SPECIALIST
        GILLIS") and the audio carries another ("Polaris Dawn SpaceX"). No amount of
        re-ranking or stop-word trimming bridges a zero-overlap gap — only naming the thing
        does, and only a model that knows the event can name it.

        Deliberately NOT a paraphrase: rephrasing was measured worthless for the lexical
        channel because it reproduces the very vocabulary the query already failed with.
        Returns [] on a malformed reply.
        """
        prompt = (
            "Bạn giúp tìm một khoảnh khắc trong kho video TIN TỨC tiếng Việt. Kho đã được "
            "OCR (chữ hiện trên màn hình, CÓ DẤU) và ASR (lời nói, CÓ DẤU).\n"
            "Cho truy vấn mô tả NỘI DUNG dưới đây, hãy đoán những CHUỖI CHỮ CỤ THỂ nhiều khả "
            "năng XUẤT HIỆN trong chính đoạn video đó — KHÔNG diễn đạt lại truy vấn.\n"
            "QUY TẮC:\n"
            "1. Dùng TRI THỨC THẾ GIỚI: nhận ra sự kiện/nhân vật/tổ chức cụ thể thì GỌI TÊN "
            "nó. VD 'phóng tàu vũ trụ tư nhân, 4 phi hành gia' → 'Polaris Dawn', 'SpaceX'.\n"
            "2. Ưu tiên TÊN RIÊNG, tên tổ chức, địa danh, chức danh, con số, đơn vị — thứ "
            "hiếm gặp. BỎ từ phổ thông ('người', 'hình ảnh', 'đoạn video').\n"
            "3. Tên tiếng Việt phải GIỮ ĐÚNG DẤU ('Biển Đông', không phải 'Bien Dong') — bộ "
            "phân tích của kho giữ dấu nên chữ mất dấu sẽ KHÔNG khớp.\n"
            "4. Thêm cả dạng NHÃN CHỮ-TRÊN-MÀN viết HOA nếu có (VD 'MISSION SPECIALIST').\n"
            "5. Mỗi mục 1-4 từ. Tối đa 12 mục. KHÔNG chắc thì trả ÍT — đừng bịa tên nghe hợp "
            "lý, một tên sai mà có thật trong kho sẽ kéo về nhầm video.\n"
            'Trả JSON: {"keywords": ["...", "..."]}.\n'
            f"Truy vấn: {query}"
        )
        # temperature 0: the same query must yield the same keywords, or every A/B on this
        # channel measures the sampler instead of the channel — the exact trap that made a
        # week of July runs unreadable until the bridge temperature was pinned to 0.
        resp = await self._json_chat(prompt, 0.0)
        return self._parse_json_list(resp.choices[0].message.content, "keywords")[:12]

    async def extract_objects(self, query: str) -> list[str]:
        # "Gom ĐỦ vật phụ": chỉ lấy danh từ đầu ("đàn hổ…" → Tiger) thì chip lọc thưa thớt
        # so với câu thật — đề thi mô tả dài thường kèm cờ/xe/dụng cụ/món ăn quanh chủ thể
        # chính, và mỗi vật đó là một mảnh lọc hợp lệ trên nhãn OIV4 của khung.
        prompt = (
            "Trích CÁC đối tượng hữu hình trong truy vấn tiếng Việt sau, ánh xạ "
            "sang tên thực thể Open Images V4 bằng tiếng Anh, viết Hoa chữ đầu "
            "(ví dụ: Person, Car, Bicycle, Skyscraper, Dog, Flag). Chỉ object nhìn thấy "
            "được. Gom ĐỦ mọi vật được nhắc, kể cả vật PHỤ trong phần mô tả bối cảnh "
            "(cờ, xe cộ, xe máy, công trình, món ăn, dụng cụ, động vật khác…), mỗi vật "
            "một thực thể, tối đa 8. Trả JSON: {\"entities\": [\"...\"]}.\n"
            f"Truy vấn: {query}"
        )
        resp = await self._json_chat(prompt, 0.0)
        # Cắt theo đúng "tối đa 8" đã hứa trong prompt: LLM vượt hạn thì danh sách dài
        # loang ra AND-filter của /kis/objects và pha loãng kênh vật thể.
        return self._parse_json_list(resp.choices[0].message.content, "entities")[:8]

    async def clean_text(self, raw: str, kind: str) -> str:
        raise NotImplementedError("Phase 1 implementation")

    async def summarize(self, text: str) -> str:
        raise NotImplementedError("Phase 1 implementation")

    async def decompose_trake(self, query: str) -> list[dict]:
        import json

        # ONE call does decompose + EN-translate + OIV4-objects so each per-event
        # KIS search runs with ZERO LLM calls (see per_event_searcher). Big TRAKE
        # latency win: ~1 LLM total instead of decompose + (translate+extract)×N.
        prompt = (
            "Phân rã hành động trong truy vấn tiếng Việt thành các sự kiện con "
            "THEO THỨ TỰ THỜI GIAN (mỗi sự kiện = 1 khoảnh khắc NHÌN THẤY ĐƯỢC). "
            "Với MỖI sự kiện cung cấp ĐẦY ĐỦ:\n"
            "- description: mô tả ngắn tiếng Việt.\n"
            "- en_queries: 3-4 câu mô tả THỊ GIÁC bằng TIẾNG ANH, mỗi câu ≈8-12 từ cụ thể, cho bộ mã hoá ảnh CLIP "
            "(câu đầu dịch SÁT; thay địa danh/tên riêng VN bằng mô tả NGOẠI HÌNH màu/chất liệu/kiến trúc/"
            "trang phục/hình khối; chỉ tả thứ nhìn thấy, KHÔNG tả âm thanh; nếu có PHỦ ĐỊNH "
            "(không/chẳng/no/not) thì ĐỪNG đưa khái niệm bị phủ định vào câu, chỉ tả thuộc tính tích cực).\n"
            "- objects: thực thể Open Images V4 tiếng Anh viết Hoa chữ đầu "
            "(vd Person, Car, Bicycle, Traffic light) cho vật nhìn thấy; [] nếu không chắc.\n"
            "- order: số thứ tự bắt đầu từ 0.\n"
            'Trả JSON: {"events": [{"description":"...","en_queries":["...","...","..."],"objects":["..."],"order":0}]}.\n'
            f"Truy vấn: {query}"
        )
        resp = await self._json_chat(prompt, 0.2)
        try:
            data = json.loads(resp.choices[0].message.content)
        except (json.JSONDecodeError, TypeError):
            return []
        events = data.get("events", []) if isinstance(data, dict) else []
        out: list[dict] = []
        for i, ev in enumerate(events):
            if not isinstance(ev, dict):
                continue
            desc = str(ev.get("description", "")).strip()
            if not desc:
                continue
            enq = ev.get("en_queries", [])
            objs = ev.get("objects", ev.get("keywords", []))
            enq = [str(q).strip() for q in enq if str(q).strip()] if isinstance(enq, list) else []
            objs = [str(o).strip() for o in objs if str(o).strip()] if isinstance(objs, list) else []
            out.append(
                {
                    "description": desc,
                    "keywords": objs,  # back-compat alias
                    "en_queries": enq,
                    "objects": objs,
                    "order": int(ev.get("order", i)),
                }
            )
        out.sort(key=lambda e: e["order"])
        return out


# Backward-compatible alias — the text client is provider-agnostic now.
DeepSeekTextClient = OpenAICompatTextClient
# (The GlmVisionClient alias was dropped 2026-07-30 with the rest of the GLM removal —
#  the client has been provider-agnostic since vision moved to Gemini/Qwen. Import
#  VisionClient directly.)


class LlmFactory:
    """Build LLM clients from settings. SoT for which provider serves which task."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def vision(self) -> VisionLLM:
        """VLM for VQA (pool sweep) + KIS pairwise rerank — vLLM local → Token Plan.

        ``qa_thinking`` đi theo setting: chỉ đổi body của ``vqa()``, ``rerank_pairwise``
        trong cùng client vẫn tắt thinking.
        """
        return VisionClient(vision_chain(self._settings),
                            anh_max_px=self._settings.vlm_image_max_px,
                            qa_thinking=self._settings.qa_thinking)

    def qa_strong_vision(self) -> VisionLLM:
        """VLM cho lượt hỏi GHIM MỘT KHUNG ("Chạy lại VQA với khung này").

        ``QA_STRONG_MODEL`` (vd ``plan:qwen3.8-max``) đứng TRƯỚC cả chuỗi ``vision()`` thường:
        1 ảnh/lần bấm nên giá gần như không đáng kể, mà đây là đúng khoảnh khắc người soi
        cần cặp mắt mạnh nhất — quét pool thì vẫn dùng ``vision()`` cho rẻ. Chuỗi thường đứng
        phía sau làm lưới: hết credit/mất mạng thì lượt ghim vẫn có vLLM trả lời, đúng hướng
        fallback đã đo 09/08. Để trống hoặc pin không hợp lệ = dùng nguyên ``vision()``.
        """
        s = self._settings
        if s.qa_strong_model:
            pinned = single_model_chain(s, s.qa_strong_model)
            if pinned:
                return VisionClient(pinned + vision_chain(s), anh_max_px=s.vlm_image_max_px,
                                    qa_thinking=s.qa_thinking)
        return self.vision()

    def caption_vision(self) -> VisionLLM:
        """VLM for CAPTION + video-query — qwen3-vl-30b-a3b, api|local per
        ``vision_serving_mode``. Split from ``vision()`` (VQA/rerank stay gemini)."""
        return VisionClient(caption_chain(self._settings), anh_max_px=self._settings.vlm_image_max_px)

    def text(self) -> TextLLM:
        """Main text client — DeepSeek (see ``text_chain``)."""
        return OpenAICompatTextClient(text_chain(self._settings), label="text")

    def text_pinned(self, model: str) -> TextLLM:
        """Text client on ONE named model (``provider:model``), else the normal text chain.

        For tasks whose capability is model-specific rather than provider-specific — naming a
        real-world event from a description is one: measured 2026-07-30, the chain's own
        primary returned an empty reply on exactly that prompt while another model on the same
        relay answered it. Falls back rather than raising, so a bad pin degrades to a working
        search instead of a dead one.
        """
        chain = single_model_chain(self._settings, model) if model else []
        return OpenAICompatTextClient(chain or text_chain(self._settings), label="text")

    def text_for_expansion(self) -> TextLLM:
        """Text client for the expansion/paraphrase task.

        Default: the same cost-ordered chain as ``text()``. If ``settings.expansion_model`` is
        set, it pins a single model instead (provider routed by an explicit prefix).
        """
        s = self._settings
        if s.expansion_model:
            chain = single_model_chain(s, s.expansion_model)
            if chain:
                return OpenAICompatTextClient(chain, label="expansion")
        return OpenAICompatTextClient(_expansion_chain(s), label="expansion")

    def text_9router_dich(self) -> TextLLM:
        """DỊCH CHÍNH qua 9router (owner 30/08: bỏ DeepSeek khỏi mảng dịch vì dịch sai).

        Cùng class client với expansion chain — prompt FAITHFUL/compact + parser giữ
        nguyên hết, chỉ đổi (url, key, model). 03/09: base_url/model nhận DANH SÁCH
        comma-separated (xem `_nine_router_pairs`) — tunnel 9router chết (máy gốc ngủ)
        thì client tự thử tier kế tiếp trong cùng một lời gọi dịch. 9router chết hết
        thì expand_query_english tự retry rồi degrade [query] như cũ; đường phục hồi
        là tắt nine_router_translate_primary, KHÔNG tự rơi về DeepSeek.
        """
        s = self._settings
        return OpenAICompatTextClient(_nine_router_pairs(s), label="dich-9router")
