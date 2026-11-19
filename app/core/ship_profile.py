"""Profile ship DONG BANG: kenh nao PHAI song thi server moi duoc nhan luu luong.

Vi sao can, khi `g0_gate.required_channels()` da suy tu cau hinh: vi no suy **theo** cau
hinh. Ai doi mot mac dinh thi danh sach kenh bat buoc tu doi theo, va cong van bao xanh —
cong di theo cau hinh thay vi kiem tra cau hinh. Cai do bat duoc "kenh chet ma cau hinh
noi la can", nhung khong bat duoc "cau hinh da lech khoi ban da chot".

Nen o day dao chieu phu thuoc: **profile la ban khai bao, cau hinh song phai KHOP no**.
Lech mot truong la `/ready` do kem danh sach lech — khong am tham hap thu.

Pham vi: cac co quyet dinh **kenh nao nam tren duong phuc vu**, cong voi cac gia tri vo
huong da duoc chot bang phep do. Cac co con lai cua duong nop (rerank_top_n,
radius/head/protect) van thuoc P2.1 — mot nguon cau hinh chung cho deploy va eval.

`multi_query_n` da vao day 14/08: doc `request_flags` cua ca 31 manifest trong
`eval/reports/score-*.manifest.json` thi **31/31 deu chay 1**, nen 1 la gia tri duy nhat
co bang chung tren bed 211 cau. Truoc do no bi giu ngoai profile vi mau thuan "4 vs shipped
1" chua ai lam chu — ghim mot gia tri luc do la gia vo rang mau thuan da duoc giai.

Cac co PHU THUOC MOI TRIEN KHAI (local_pe_core, local_index_group, warm_encoder) **khong**
duoc ghim: Colab va may local khac nhau la dung, khong phai lech.
"""
from __future__ import annotations

import hashlib
import json

from app.core.settings import Settings

PROFILE_NAME = "batch-L-so-tuyen"
PROFILE_VERSION = "2026-08-17"

# Khai bao dong bang. True = kenh nam tren duong phuc vu, phai co doc thi /ready moi xanh.
CHANNEL_DECLARATION: dict[str, bool] = {
    "ocr": True,             # BM25, khong co cong tac tat
    "asr": True,             # BM25, khong co cong tac tat
    "captions": True,        # BM25, khong co cong tac tat
    "captions_dense": True,  # ship: BAT  (settings.caption_dense_channel)
    "objects": False,        # ship: TAT  (A/B 08/08: 0,4338 -> 0,4014 khi bat)
}

# Gia tri vo huong da chot bang phep do. Kien duyet 14/08 sau khi P2.1a doc het manifest.
SETTING_DECLARATION: dict[str, float] = {
    # 31/31 luot do neo chay 1. So duy nhat ung ho 4 la bo K01/K02 (n=60, gate 0,07:
    # R@1 0,533 vs 1 -> 0,517) — bed khac, co khac, khong so duoc voi bed 211 cau.
    # Luu y: n<2 lam `kis_expand_confidence_gate` thanh vo hieu (_should_widen tra False
    # ngay). Gate giu nguyen, khong xoa — doi lai 4 la no song lai.
    "multi_query_n": 1,
    # Kien chot 17/08. Phai nam o day chu khong chi o `settings.py`, vi `Settings` khong
    # dat `env_prefix` nen mot dong `MMR_GAP_SECONDS=15.0` sot lai trong `.env` cua may ao
    # DE duoc mac dinh moi ma khong ai hay. Khai o day thi `/ready` do va goi ten cho lech,
    # thay vi dem thi lang le chay lai gia tri cu.
    "mmr_gap_seconds": 0.0,
}


def required_channels() -> tuple[str, ...]:
    """Kenh bat buoc theo BAN KHAI BAO — khong doc cau hinh song.

    Doc cau hinh song la viec cua `drift()`: hai cau hoi khac nhau, gop lai thi mat ca hai.
    """
    return tuple(name for name, bat_buoc in CHANNEL_DECLARATION.items() if bat_buoc)


def profile_hash() -> str:
    """Hash on dinh cua ban khai bao. Doi mot co la doi hash — dung de doi chieu
    deploy voi eval, va de mot ban ghi so co the tro lai dung profile da chay."""
    canonical = json.dumps(
        {"name": PROFILE_NAME, "version": PROFILE_VERSION, "channels": CHANNEL_DECLARATION,
         "settings": SETTING_DECLARATION},
        sort_keys=True, separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def profile() -> dict:
    return {"name": PROFILE_NAME, "version": PROFILE_VERSION,
            "hash": profile_hash(), "required_channels": list(required_channels()),
            "settings": dict(SETTING_DECLARATION)}


def _object_filter_default() -> bool:
    from app.schema.search_request import KisSearchRequest  # lazy: tranh vong import

    return bool(KisSearchRequest.model_fields["use_object_filter"].default)


def drift(settings: Settings) -> list[dict]:
    """Cho nao cau hinh SONG lech khoi ban khai bao. Rong = khop.

    Nem tiep loi doc cau hinh (khong nuot thanh "khong lech"): khong doc duoc thi phai do,
    cung ly le voi `g0_gate.G0ConfigError`.
    """
    lech = []
    kiem = (
        ("settings.caption_dense_channel", CHANNEL_DECLARATION["captions_dense"],
         bool(settings.caption_dense_channel)),
        ("KisSearchRequest.use_object_filter", CHANNEL_DECLARATION["objects"],
         _object_filter_default()),
    )
    for ten, khai_bao, thuc_te in kiem:
        if khai_bao != thuc_te:
            lech.append({"key": ten, "profile": khai_bao, "dang_chay": thuc_te})
    for ten, khai_bao in SETTING_DECLARATION.items():
        thuc_te = getattr(settings, ten)
        if khai_bao != thuc_te:
            lech.append({"key": f"settings.{ten}", "profile": khai_bao, "dang_chay": thuc_te})
    return lech


def channel_on_serving_path(name: str) -> bool:
    """Kenh nay co nam tren duong phuc vu theo profile khong.

    Duoc `_kis_search_core` dung de tu choi mot override bat kenh KHONG co trong profile
    khi kenh do chua san sang — mot request khong duoc quyen bien kenh chet thanh kenh song.
    """
    return bool(CHANNEL_DECLARATION.get(name, False))
