"""Application settings loaded from .env / environment variables."""
from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # App
    environment: str = Field(default="dev", description="dev|staging|prod")
    version: str = Field(default="0.1.0-phase0")
    allowed_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:18100",
            "http://127.0.0.1:18100",
        ],
        description="Production CORS allowlist (dev/staging use '*'). React SPA on :18100.",
    )

    # Encoder choice — locked after Phase 0 bench
    vn_encoder_model: str = Field(
        default="BAAI/bge-m3",
        description="Phase-0 Tier-A winner (avg nano-VN-MTEB R@10 0.7224, most "
        "consistent across msmarco/hotpot/climate). No query/passage prefix needed.",
    )
    vn_encoder_dim: int = Field(default=1024, description="bge-m3 dense embedding dim.")
    visual_encoder_model: str = Field(
        default="PE-Core-bigG-14-448",
        description="OpenCLIP model name (Meta Perception Encoder, 1280-dim).",
    )
    visual_encoder_pretrained: str = Field(
        default="meta",
        description="OpenCLIP pretrained tag — PE-Core weights ship under 'meta' "
        "(NOT 'hf-hub:timm/...', which open_clip rejects).",
    )
    visual_encoder_dim: int = Field(default=1280, description="PE-Core-bigG-14-448 image embed dim.")

    # Milvus
    milvus_host: str = Field(default="localhost")
    milvus_port: int = Field(default=19530)
    milvus_collection_pe_core: str = Field(default="keyframes_pe_core")
    milvus_collection_vn: str = Field(default="keyframes_bge_m3")
    milvus_collection_videos: str = Field(default="videos_summary")

    # Local index (no-Docker demo): serve KIS from BTC CLIP-B/32 features in-memory
    # instead of Milvus. Real BTC vectors + CLIP text query + on-disk keyframes.
    local_index: bool = Field(default=False, description="1 → build the in-memory CLIP index at startup")
    local_pe_core: bool = Field(
        default=False,
        description="1 → build the in-memory PE-Core (1280-d) index from DATA AIC 2025/"
        "pe-core-features instead of CLIP-B/32 (overrides local_index). Query encoder = "
        "open_clip PE-Core on CPU. Used to measure whether PE-Core breaks the CLIP recall ceiling.",
    )
    warm_encoder: bool = Field(
        default=False,
        description="1 → load the visual then VN text encoder at startup instead of on the "
        "first request, so /api/v1/ready can gate traffic until both are warm. Without it the "
        "first real query pays the model-load cost (measured 94-117s cold on CPU).",
    )
    g0_snapshot_ttl_s: int = Field(
        default=300,
        description="Tuoi toi da cua snapshot G0 truoc khi /api/v1/ready coi no la HET HAN "
        "va tra 503. Mot snapshot chup luc boot khong chung minh duoc ES con song 3 tieng "
        "sau; khong co han dung thi ES chet giua buoi van de /ready xanh mai. Tac vu nen "
        "chup lai moi ttl/2 (app.core.lifespan).",
    )
    local_index_group: str = Field(default="all", description="'all' = every video with local images (~216); or one group e.g. L21")
    local_index_require_images: bool = Field(
        default=True, description="keep only videos whose keyframe JPGs exist locally (displayable)"
    )

    # ElasticSearch
    es_host: str = Field(default="http://localhost:9200")
    es_index_asr: str = Field(default="asr_transcripts")
    es_index_ocr: str = Field(default="ocr_text")
    es_index_captions: str = Field(default="captions")
    # One doc per video of untimestamped speech (scripts/build_asr_video_channel.py). Queried
    # separately from the frame-level channels: its docs carry a placeholder frame_idx and would
    # pollute them. EMPTY since 31/07 — see asr_video_prior_alpha.
    es_index_asr_video: str = Field(default="asr_video")
    # Caption text embedded with the VN encoder (scripts/build_caption_dense_channel.py). Same
    # text as the BM25 `captions` channel, indexed by meaning instead of by word.
    es_index_captions_dense: str = Field(default="captions_dense")
    es_index_objects: str = Field(default="objects")

    # MongoDB
    # DEV default has no credentials (matches docker-compose dev parity).
    # Production must override via env: mongodb://USER:PASS@HOST:PORT/?authSource=admin
    mongo_uri: str = Field(default="mongodb://localhost:27017")
    mongo_db: str = Field(default="aic2026")

    # MinIO / S3
    minio_endpoint: str = Field(default="localhost:9000")
    minio_access_key: str = Field(default="minioadmin")
    minio_secret_key: str = Field(default="minioadmin")
    minio_bucket_keyframes: str = Field(default="keyframes")
    minio_secure: bool = Field(default=False)

    # LLM keys
    # Every chain runs Token Plan → DeepSeek direct (+ local vLLM per vision_serving_mode).
    # The z.ai tier reads its key straight from env (see llm_factory._zai_tier).
    deepseek_api_key: str | None = Field(default=None)

    google_translate_api_key: str | None = Field(
        default=None,
        description="GOOGLE_TRANSLATE_API_KEY — Cloud Translation v2 chính thức (free tier "
        "500k chars/tháng). Chỉ phục vụ nút 'Soi bản dịch thứ hai' trong box dịch để đối "
        "chiếu với query_en của engine; KHÔNG nằm trên hot path search.",
    )

    nine_router_key: str | None = Field(
        default=None,
        validation_alias="9ROUTER_KEY",
        description="9ROUTER_KEY — key 9router (OpenAI-compatible). Nguồn 'soi bản dịch "
        "thứ hai' ưu tiên trước GT; chết thì tự rơi xuống GT.",
    )
    # Danh sách comma các endpoint 9router (OpenAI-compatible), tách ở _nine_router_pairs
    # (llm_factory). Trống = không có tier dịch 9router. Đặt NINE_ROUTER_BASE_URL trong .env.
    nine_router_base_url: str = Field(default="")
    # Tier ghi tường minh trong tên model — cú pháp tier(number) của 9router.
    # high(medium): chốt 30/08 sau benchmark 3 cấu hình — nhanh ngang, chọn theo dư địa chất lượng câu phức tạp.
    nine_router_model: str = Field(default="ag/gemini-3.7-flash-high(medium)")
    nine_router_translate_primary: bool = Field(
        default=True,
        description="9router LÀ DỊCH CHÍNH của expand_query_english (30/08). Tắt khi "
        "9router/tunnel chết để quay lại expansion chain — không có đường tự rơi về "
        "DeepSeek khi đang chạy vì DeepSeek đã bị loại khỏi mảng dịch.",
    )

    # Vision provider (2026-07). Gemini author + Qwen MaaS verifier/fallback,
    # both OpenAI-compatible. Party-hunt A/B: gemini-3.5-flash-lite 8/8 (~3.7s); qwen3-vl-235b 8/8
    # (independent family). Field name → UPPER env (GEMINI_API_KEY / QWEN_MAAS_API_KEY). See vision_chain.
    # Gemini fields are RETAINED but UNROUTED (cut 2026-07-31, owner decision: only
    # paid-per-call provider). Kept so an existing GEMINI_API_KEY in .env still parses and so
    # `_kwargs_for` keeps its defence-in-depth branch — NOT because any chain reads them.
    # Setting the key does nothing; see llm_factory.single_model_chain.
    gemini_api_key: str | None = Field(default=None, description="GEMINI_API_KEY — UNUSED, provider cut 31/07.")
    gemini_base_url: str = Field(
        default="https://generativelanguage.googleapis.com/v1beta/openai",
        description="Gemini OpenAI-compatible endpoint. UNROUTED — kept for _kwargs_for only.",
    )
    # Alibaba Personal Token Plan — a SEPARATE key and endpoint from QWEN_MAAS_API_KEY; the
    # MaaS key returns 401 here and vice versa, so the two must never share a variable. Từ
    # 26/08 là cloud tier ĐẦU TIÊN của mọi chuỗi (relay đã cắt): prepaid ~600 token/credit ⇒
    # ~6M token/tuần, xài trước tiền mới của DeepSeek direct. Catalog là namespace riêng —
    # `deepseek-v4-flash` 403s ở đây trong khi `deepseek-v4-flash-0731` chạy được (đo 04/08).
    qwen_plan_api_key: str | None = Field(default=None, description="QWEN_PLAN_API_KEY — Alibaba Token Plan.")
    qwen_plan_base_url: str = Field(
        default="https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1",
        description="Qwen Personal Token Plan OpenAI-compatible endpoint (Singapore region).",
    )
    # Plan carries no `qwen3-vl-*` id, but four of its text-named models DO accept images
    # (probe 2026-08-04 on a real keyframe: qwen3.6-flash / qwen3.7-plus / qwen3.8-max /
    # qwen3.8-max-preview each read the clock, the channel logo and the Vietnamese ticker
    # verbatim, 4/4). qwen3.6-flash is the pick: same 4/4, fastest, and the 3.8 family was
    # ruled out on price by the owner — for the BULK path. Never infer multimodality from a
    # model name.
    qwen_plan_vision_model: str = Field(default="qwen3.6-flash")
    qwen_plan_text_model: str = Field(
        default="deepseek-v4-flash-0731",
        description="Plan-only id; the undated `deepseek-v4-flash` on DeepSeek direct 403s here.",
    )
    # VLM "mắt mạnh" cho lượt hỏi GHIM MỘT KHUNG ("Chạy lại VQA với khung này"): 1 ảnh/lần
    # bấm nên giá gần như không đáng kể, đổi lấy chất lượng cao nhất đúng lúc người đang soi.
    # Tiền tố provider bắt buộc (xem single_model_chain); để trống = dùng lại vision() thường.
    qa_strong_model: str | None = Field(
        default=None,
        description="QA_STRONG_MODEL — VLM ghim cho /qa/answer có video_id+frame_idx, "
        "vd 'plan:qwen3.8-max'. Trống = dùng vision_chain bình thường.",
    )
    # 29/08 công tắc riêng cho VQA: True = loi goi vqa() mang thinking BAT (moi gateway
    # mot chinh ta — _kwargs_for dich ca hai chieu). caption + pairwise rerank VAN TAT:
    # do 30/07 thinking tren caption la 1480 token/9,1s vs 33 token/4,9s khong mat chat
    # luong doc. Mac dinh False vi gia la that (QA chain tung 38-44s) — CHI bat sau khi
    # A/B bed QA that (run_suite.py --tasks qa, 2 luot QA_THINKING=0/1) tang ti le dung.
    qa_thinking: bool = Field(
        default=False,
        description="QA_THINKING — turn reasoning ON for VQA answers only; caption and "
        "pairwise rerank stay off. Enable only after an A/B on the real QA bed shows a "
        "measured accuracy gain worth the extra latency.",
    )
    # There is deliberately NO `vision_model` field. The VQA/rerank model is whichever tier
    # of `vision_chain()` answers first; no single setting names it. A field that held the
    # Gemini id outlived the 31/07 Gemini cut, was read by nothing in app/, and kept being
    # reported as "the VLM" in eval manifests long after that model had left the chain.
    vision_fallback_model: str = Field(
        default="qwen3-vl-235b-a22b-instruct",
        description="UNUSED, relay cut 26/08 — tier kiểm định họ Qwen3-VL-235b đã đi cùng MaaS.",
    )
    # Split-role caption backend (decision 23/07). VQA/rerank stay on vision_chain
    # (gemini fast); CAPTION + video-query run qwen3-vl-30b-a3b (reads VN on-screen
    # text ~1.5x gemini, MoE 3B-active → fast). SAME weights offline (Colab bulk) +
    # online → one integration, two backends switched by vision_serving_mode.
    vision_serving_mode: str = Field(
        default="api",
        description="Caption/video-query backend: 'api' = Qwen MaaS free-quota "
        "(home / preliminary round, needs internet) · 'local' = vLLM on A100 "
        "(on-site final, stable p90 — MaaS free-tier p90 spikes 12-34s on throttle). "
        "Since 09/08 vision_chain + caption_chain honour this: 'local' also routes VQA + "
        "pairwise rerank to the vLLM. Since 10/08 text_chain does too, so the VN->EN bridge "
        "(feeds ~82% of the exam, KIS) no longer needs internet in local mode. One A100 "
        "serves one model, so local mode collapses every LLM role (vision AND text) onto "
        "caption_model — a QUALITY change, not just latency; VQA and VN->EN answers on "
        "the local model have not been measured against the cloud chain (see ban-giao 13.10/13.11).",
    )
    caption_model: str = Field(
        default="qwen3-vl-30b-a3b-instruct",
        description="Caption/video-query VLM id. A/B 23/07 (12 frames): 12/12 valid "
        "JSON, most objects (obj 4.5), reads on-screen '60'. Kimi + qwen2.5-7b LOST "
        "(echo prompt / no diacritics). Served name matches local vLLM --served-model-name.",
    )
    vision_local_base_url: str = Field(
        default="http://localhost:18001/v1",
        description="OpenAI-compat endpoint of the local vLLM caption server "
        "(used when vision_serving_mode='local'; see scripts/serve_local_vllm.py). "
        "Port 18001 (A14, 10/08; was 8000) — .env (VISION_LOCAL_BASE_URL, written from "
        "serve-stack.ipynb CFG['VLLM_PORT']) overrides this on the exam server; this "
        "default only matters when .env does not set it.",
    )
    # deepseek-chat was RETIRED — the API now 400s with "supported API model names are
    # deepseek-v4-pro or deepseek-v4-flash". That 400 killed the VN→EN bridge silently
    # (query_expansion_en_failed warning only), so the untranslated VN query hit PE-Core
    # and dense recall collapsed. Probed 2026-07-25: v4-flash 1.5s, v4-pro 3.1s, both
    # translate correctly → flash is the low-latency tier deepseek-chat used to serve.
    deepseek_text_model: str = Field(default="deepseek-v4-flash")

    # Expansion follows the DeepSeek text chain by default. Set expansion_model to PIN a
    # single model instead — address a relay explicitly with a provider prefix
    # (`maas:` / `aibox:` / `shopaikey:` / `deepseek:`), since the same id can live on several
    # gateways. A bare non-deepseek name resolves to NOTHING rather than guessing a gateway.
    # `gemini:` is NOT a valid prefix — the only paid-per-call provider was cut 2026-07-31.
    expansion_model: str = Field(
        default="",
        description="Empty = use the DeepSeek text chain. Non-empty pins one model for "
        "expansion, e.g. deepseek-v4-flash | maas:qwen3.7-flash | aibox:glm-5.2",
    )

    # Auth (login wall for the public tunnel) — gates the expensive LLM endpoints
    # so only the 5 team members can drive them. Secrets live in .env (gitignored).
    auth_enabled: bool = Field(default=True, description="False disables the login wall (local dev only)")
    auth_jwt_secret: str = Field(
        default="dev-insecure-change-me",
        description="HMAC secret for signing session tokens. MUST be overridden in .env (AUTH_JWT_SECRET).",
    )
    auth_token_ttl_hours: int = Field(default=12, description="session token lifetime")
    # (so the app runs before the widget is created); set both to enforce it.

    # Retrieval knobs (tunable via X-Eval-Config header per phase-07)
    rrf_k: int = Field(default=60)
    mmr_lambda: float = Field(default=0.7)
    # 0 = TAT phat trung lap theo thoi gian. Truoc 17/08 la 15.0, tuc hai khung cung video
    # cach nhau duoi 15 giay thi khung sau bi tru 1.0 diem. Do tren gold BTC that (bed
    # btc37) o dung cau hinh dang chay (`--neighbor-radius 4`): tat phat duoc +0,0162.
    # Con so +0,134 tung thay la do o `r=0` — mot cau hinh khong ai ship — vi khong chen
    # lang gieng thi phat thoi gian moi thuc su vut mat khung dung.
    mmr_gap_seconds: float = Field(default=0.0)
    rerank_top_k: int = Field(default=50)
    # Soft boilerplate down-weight: multiply a fused hit's score by
    # (1 - beta * spread/spread_max) where spread = #other-videos the frame appears
    # in (precomputed in boilerplate_spread_map_path). beta=0 → OFF (no-op, reversible).
    # Demotes logos/slates/heavily-repeated framing without deleting any data; soft
    # (∝ spread) so repetitive-but-real content is only nudged, true boilerplate sinks.
    boilerplate_downweight_beta: float = Field(default=0.0)
    # Video-level ASR prior: multiply a fused hit's score by (1 + alpha * relevance-of-its-video's
    # speech). Promotes frames from videos that TALK about the query; frames from unmatched videos
    # keep their score. 0 = OFF.
    #
    # OFF since 31/07: the only thing that ever filled `asr_video` was another team's AIC-2025
    # baseline bundle, so the +0.0044 below was measured on borrowed speech. Index dropped.
    # Turn back on once the channel is rebuilt from our own qwen3asr transcripts, and re-measure
    # before trusting any alpha — the old number does not transfer to different text.
    #
    # For reference, the borrowed-data measurement: 0.5 over 61 BTC KIS queries, paired on 3
    # pinned translations, +0.0044 (+0.0066, +0.0032, +0.0033) for one extra ES query per search.
    # Small on purpose — untimestamped speech put the gold video in its top 3 on only 16/61.
    asr_video_prior_alpha: float = Field(default=0.0)
    boilerplate_spread_map_path: str = Field(default="data/boilerplate_spread.json")
    # Max keyframes from one video allowed in KIS top_k (lặp-frame guard). MMR's
    # temporal gap only spaces same-shot <15s; this caps a video flooding results at
    # ANY time gap (visual MMR is off). 0 = no cap. Applied after MMR, before top_k.
    kis_max_per_video: int = Field(default=3)
    caption_dense_channel: bool = Field(
        default=True,
        description="Search the caption text by MEANING (bge-m3 kNN) as its own RRF ranker, "
        "alongside the word-matching BM25 caption channel — a caption reading 'người đàn ông áo "
        "đỏ' should answer a query phrased 'áo màu đỏ'. Was OFF while the caption corpus was "
        "empty, since a channel measured before it has coverage measures noise (the OCR channel "
        "taught us that at 4% coverage). Turned ON 2026-08-05 once 176,707 caption vectors were "
        "indexed and scored: KIS 0.636 off -> 0.643 on, on the deterministic --use-en arm of the "
        "28-query L bed. Small but real, and it is the only channel that can reach the 49-of-75 "
        "queries whose gold frame shares no token with the query. Costs one query encode per "
        "search. Needs the captions_dense index (scripts/build_caption_dense_channel.py); "
        "without it the channel logs a warning and contributes nothing.",
    )
    kw_expansion_model: str = Field(
        # relay aibox da cat 26/08 — trong = dung expansion chain
        default="",
        description="Model that names what a query only describes, for kw_expansion_channel. "
        "PINNED away from the default text chain because the capability is model-dependent, "
        "measured 2026-07-30 on the Polaris-Dawn query: deepseek-v4-flash and -pro returned "
        "EMPTY, kimi-k2.7-code honestly returned [] (did not recognise it), qwen3.7-max named "
        "SpaceX / Crew Dragon / Jared Isaacman. qwen3.7-max is text-only (it 400s on images), "
        "so using it here costs no other role. Empty string = fall back to the text chain.",
    )
    kw_expansion_channel: bool = Field(
        default=False,
        description="Ask the text LLM for the Vietnamese / on-screen strings the clip itself "
        "would carry (proper nouns, org names, screen labels) and search the OCR/ASR indices "
        "with THOSE, as a separate half-weighted ranker. The dense channel is fed English "
        "because PE-Core is English-centric; this is the mirror move for the lexical side, "
        "which indexes Vietnamese with diacritics. It exists because the query's own words "
        "often cannot reach the gold at all: measured 2026-07-30, the gold frame shares ZERO "
        "tokens with its query on 49 of 75 BTC queries. Costs one LLM call per search "
        "(cached). OFF until the gate probe shows gold_frame_rank<=300 rising from its 13/75 "
        "baseline — a channel enabled before it is measured is how OCR taught us to measure "
        "coverage first.",
    )
    es_index_captions_dense_en: str = Field(
        default="",
        description="Index holding EN-translated captions (scripts/translate_captions_en.py + "
        "build_caption_dense_channel.py --captions-subdir captions_en). EMPTY = plan A: ask the "
        "Vietnamese captions_dense index cross-lingually with the EN query, which costs no "
        "index and no GPU. SET = plan B: same-language EN↔EN matching, at the price of machine "
        "translation stacked on machine-written captions. One flag picks which, so the channel "
        "code, the weight, and the health entry stay identical between the two.",
    )
    caption_dense_en_channel: bool = Field(
        default=False,
        description="Ask the SAME captions_dense index a second time, with the EN translation "
        "the visual channel already paid for, as its own ranker. bge-m3 is multilingual, so an "
        "EN query can reach a VN caption cross-lingually. Costs one extra text encode per "
        "search and NO new index. The translation is currently used by the visual channel only "
        "— measured 2026-08-10, turning it off drops KIS from 0.5308 to 0.1412, so it carries "
        "most of the signal and asking the caption text with it too is the cheapest way to find "
        "out whether that signal reaches the text side as well. OFF until measured: a second "
        "ranker over the same index can just as easily displace correct rows as add them, which "
        "is exactly what halving dense_caption did (see _facet_to_channel).",
    )
    protect_dense_head: bool = Field(
        default=True,
        description="Keep rank 1 of a KIS result on the dense channel's own best frame, so the "
        "BM25 text channels can add rows below it but never displace it. The submission score "
        "is max R-Score over top-{1,5,20,50,100}, which makes rank 1 worth a fifth of the score "
        "and a displacement out of it unrecoverable. Measured over 61 BTC queries: text fusion "
        "alone +0.0120, text fusion with rank 1 held +0.0350. KIS only — QA re-ranks by its "
        "retrieval x VQA composite and TRAKE re-sorts temporally, so neither can keep rank 1.",
    )
    yield_lone_head_top_n: int = Field(
        default=5,
        description="How far down a KIS result to look for a frame with >=2 channel votes when "
        "rank 1 has only one. 0 disables the rule. Rank 1 is a fifth of the submission score, "
        "so it should go to the frame with the most independent evidence rather than the highest "
        "fused number. Measured 2026-08-19 with protect_dense_head ON (i.e. gain on top of it): "
        "bed 211 KIS R@1 74->78 / BTC 0.7090->0.7128, BTC gold 22 R@1 7->8 / BTC 0.7545->0.7636. "
        "The window rarely binds â€” 43 of 48 fires take the row at rank 2 â€” so this is really a "
        "narrowing of protect_dense_head, which reinstates the dense frame over rows that scored "
        "higher; 50 loses, because far down the list two agreeing channels are two channels "
        "agreeing on the wrong frame. KIS only, and skipped when the VLM reranker ran â€” a channel "
        "count must not overrule a verdict made by looking at the pixels.",
    )
    kis_rerank: bool = Field(
        default=False,
        description="Cascade rerank for KIS: after fusion, re-order the head of the "
        "list with VLM pairwise (anchor vs each candidate). OFF by default — it "
        "costs ~1 VLM call per candidate; flip on for precision on hard queries.",
    )
    kis_rerank_top_n: int = Field(default=30, description="how many fused hits the KIS cascade reranker touches")
    # Cross-encoder cham diem (Qwen3-VL-Reranker-8B qua vLLM runner=pooling). RONG = TAT,
    # va khi tat thi kis_rerank van chay duong dau cap cu tren VLM chat — mot cong tac, hai
    # duong, khong duong nao im lang bien mat.
    #
    # Vi sao dang lam: dau cap keo theo hai chi phi chi ton tai vi trong tai la model CHAT —
    # bo phieu hai chieu (thien lech vi tri, do 18/08: 4/12 cap lat khi doi cho anh) va khung
    # neo. Cham diem la so tuyet doi nen xoa ca hai: 58 luot sinh x 2 anh -> 30 diem x 1 anh,
    # tren model 8B thay vi 27B. Do 19/08: duong dau cap 40s/cau tren A100-80G.
    #
    # KHONG dat mac dinh: server nay la tien trinh vLLM THU HAI (~20 GiB), khong phai lucnao
    # cung dung. Dat bien moi truong tro toi no thi duong moi bat.
    rerank_score_base_url: str = Field(
        default="",
        description="goc cua vLLM pooling server cho cross-encoder rerank, vd "
        "http://localhost:18002 (duong /score duoc noi them trong pointwise_rerank). "
        "Rong = dung duong pairwise cu tren VLM chat.",
    )
    rerank_score_model: str = Field(
        default="qwen3-vl-reranker-8b",
        description="ten phuc vu cua model cham diem (== --served-model-name cua "
        "scripts/serve_vllm_reranker.py)",
    )
    multi_query_n: int = Field(
        default=1,
        description="Multi-query expansion for the dense visual channel (RAG-fusion). "
        "0 or 1 = NO LLM broadening (encode the base query once). >=2 = ask the text LLM "
        "for N concise English queries (broaden + rewrite VN landmarks/proper-nouns into "
        "visual descriptions), encode + dense-search each, fuse as separate RRF rankers. "
        "SHIPPED = 1, pinned in ship_profile.SETTING_DECLARATION (Kiên 2026-08-14). Was 4 "
        "on the strength of one anecdote ('lân sư tử vàng' → L24); reading request_flags "
        "across every scoring manifest in eval/reports showed 31 of 31 anchored runs "
        "measured at n=1, so 1 is the only value with evidence on the 211-query bed. The "
        "one number favouring 4 is the K01/K02 suite (n=60, gate 0.07: R@1 0.533 vs 0.517 "
        "at n=1) — a different, smaller bed, not comparable. n=1 does NOT drop the VN→EN "
        "bridge: kis_translate_fast_path still translates once before encoding. Per-request "
        "override still wins (the UI sends 1, or 4 with its reasoning toggle).",
    )
    # Fast-path VN→EN translate: even when multi_query_n<2 (the fast, no-broaden path),
    # translate the VN query to ONE English phrase before encoding for the dense channel.
    # PE-Core is English-centric, so encoding raw VN loses recall on VN proper-noun /
    # festival / landmark queries. This is MANDATORY preprocessing (not optional reasoning):
    # it reuses expand_query_english(query, n=1) — strict translation + VN-name→appearance
    # rewrite — a single fast LLM call (~1.4s with deepseek). Degrades to raw VN on any
    # failure (gateway down → still searches). True → ON; set False to A/B the raw-VN path.
    kis_translate_fast_path: bool = Field(
        default=True,
        description="n<2 fast path: translate VN→1 EN phrase before dense encode "
        "(reuses expand_query_english n=1). False = encode raw VN (legacy n<2 behaviour).",
    )
    kis_expand_confidence_gate: float = Field(
        default=0.07,
        description="Adaptive multi-query gate (ICMR'26 00_adaptive-T2V; n=4<n=1). When "
        "multi_query_n>=2, dense-search the base EN query first and widen to N variants ONLY "
        "if its top-1 cosine < this. Higher → widen more; <=0 → always widen (legacy). "
        "CALIBRATED on the K01/K02 gold suite (vision-verified, bm25 live, KIS n=60): "
        "n=4-legacy R@1 0.433 << n=1 0.517; gate=0.07 R@1 0.533 / R@5 0.683 wins at every k "
        "(recovers n=1 and edges it). PE-Core text-image cosines run ~0.06 live, so the old "
        "0.35 was inert (> every cosine → always-widen). Re-pin if the encoder or corpus changes.",
    )

    # Soạn payload RIÊNG cho từng kênh thay vì nhân bản một câu văn cho cả năm kênh. Đo
    # 2026-08-17 trên 244 truy vấn thật: trong 11,7 từ mà truy vấn chia sẻ với văn bản của
    # khung vàng, chỉ 1,5 là từ hiếm (DF <= 1% của 354.125 tài liệu) — 87% còn lại là
    # "bên/trái/đường/xanh/áo", có mặt khắp kho. Bật cờ này thì một lượt gọi LLM (THAY chỗ
    # lượt dịch EN, không cộng thêm) trả về visual_en + onscreen_text + spoken, và mỗi kênh
    # chỉ nhận phần của nó. Chi tiết + ranh giới đo được: app/service/expansion/query_facets.py
    #
    # MẶC ĐỊNH TẮT cho tới khi đo trên một bed đủ lớn: nó đổi đầu vào của kênh mạnh nhất (cầu dịch
    # EN gánh 0,5308 -> 0,1412 khi tắt), nên phải là một arm A/B chứ không phải một bản vá
    # âm thầm. Bật để đo: QUERY_FACET_CHANNELS=true.
    query_facet_channels: bool = Field(
        default=False,
        description="một lượt LLM tách truy vấn thành visual_en / onscreen_text / spoken, "
                    "mỗi kênh nhận payload của nó thay vì cùng một câu văn",
    )

    # Query-routed fusion (phase-02). task_prior = free per-task weights (task known at
    # submission); gate = + rule-based per-query facet lift (Q-Gate, no LLM, free);
    # per_query = + LLM facet classifier tail; flat = legacy equal-weight RRF.
    # per_query (LLM per-query facet weights) measured to beat fixed task_prior on the sotuyen bed —
    # KIS top-20 +1, BTC 14.9->15.7, identical across 3 re-scores; gate regressed QA. Evidence is 37
    # queries (no wider valid bed yet), so monitor on real submissions.
    routing_mode: str = Field(default="task_prior", description="task_prior | gate | per_query | flat")
    # Split the merged BM25 channel into independent asr/ocr/caption ranker lists so the
    # per-task facet prior weights each text facet 1:1 AND a keyframe matched in >1 text
    # channel gets RRF-reinforced. False = legacy single "bm25" channel (source=max(ASR,OCR)).
    # Kept as a flag so the eval can ablate split-vs-merged once real GT lands.
    bm25_channel_split: bool = Field(default=True, description="split bm25 into asr/ocr/caption ranker lists")
    shot_pool: str = Field(default="max", description="shot representative pooling: max | mean")

    # Q&A (phase-04)
    qa_alpha: float = Field(default=0.4, description="composite = α·retrieval + (1-α)·confidence")
    # 20, not 5: the binding limit on a QA query is Cloudflare's 100s proxy cut (error 524),
    # not the GPU. At 5 a 50-candidate pool is 10 sequential rounds ~= 97s end to end, which
    # sits right against that wall — measured 19/08, one query over the wall took the whole
    # run down. At 20 it is ~3 rounds, ~30s. This is the lever qa_controller.py:77 names as
    # the one that does NOT multiply wall-clock, and the gateway tolerance it defers to is
    # now a known number.
    #
    # Paired with KV: 20 concurrent x 8192 tokens = 163,840, so the serving notebook's
    # KV_CACHE_GIB must stay >= 16 (~195k tokens). Lower it and vLLM silently queues these
    # calls back into sequential rounds, giving back exactly what this buys.
    #
    # Do NOT reach for client-side parallelism instead: running several queries at once
    # lengthens EVERY request and pushes them all over the same wall (that is the 19/08
    # failure). Widening the fan-out INSIDE one request shortens it. Opposite directions.
    vlm_max_concurrency: int = Field(default=20, description="max concurrent VLM calls")
    # Canh dai (px) toi da truoc khi gui anh cho VLM. 0 = TAT = gui anh goc. Corpus la
    # 1280x720 ~= 1.500 token thi giac/anh nen top-30 ton ~45k token prefill (~94% mot luot
    # QA) — xem app/core/thu_nho_anh.py.
    # 640 (=> 640x360) DO 25/08 tren vLLM phien A: -28% do tre mot luot QA (A-C 13,35s), phi
    # tai byte ~0 (D-C 0,68s) nen mua duoc ca chang Colab->Colab. Dung/sai carry over cung
    # model: cat 4/5->4/5, bed dem mat 21 cau 640x360 khong mat gi. Setting DUNG CHUNG voi
    # duong rerank pointwise (kis_controller.py:629) — do la canh-canh nen an toan, nhung
    # rerank o 640 CHUA do rieng; ha ve 0 la lui sach.
    vlm_image_max_px: int = Field(default=640, description="canh dai toi da (px) truoc khi gui VLM; 0 = tat, gui anh goc")
    qa_vqa_pool: int = Field(default=50, description="candidates sent to the VLM (lower = faster demo)")
    qa_context_span_frames: int = Field(
        default=600,
        description="frames either side of a candidate whose OCR/ASR/caption text is given to "
                    "the answerer. Wide on purpose: measured 2026-08-05, the two QA answers "
                    "rescued this way sat 128 and 150 frames off the gold frame. 0 disables.",
    )
    qa_context_caption: bool = Field(
        default=False,
        description="include the CAPTION channel in that window. Off by default since "
                    "2026-08-22: caption is 431 of the window's 815 tokens and costs 8.3s of a "
                    "40s QA round (20%), while dropping it lost no answer on the gold rows. "
                    "Turn back on if a query needs scene description rather than on-screen "
                    "text or speech.",
    )
    # Q&A Text-RAG (phase-03): ASR-grounded answering primary, multi-frame VQA fallback.
    qa_text_rag_conf_threshold: float = Field(default=0.6, description="below this → VQA fallback")
    qa_asr_chunk_sec: float = Field(default=8.0, description="ASR chunk window for bge-m3 index")
    qa_asr_overlap_sec: float = Field(default=2.0, description="ASR chunk overlap")
    qa_conformal_coverage: float = Field(default=0.8, description="conformal answer-set score coverage")

    # TRAKE (phase-05)
    trake_k_per_event: int = Field(
        default=200,
        description="KIS candidates per sub-event. 200, not 50: on the real competition bed "
        "(5 scorable TRAKE queries, gold events 6-45s apart) 50 found the right video for 2 of 5 "
        "and 200 found 3 of 5, lifting BTC partial credit 0.100 -> 0.233 with no query regressing; "
        "reran identically, so it is not run-to-run noise. The DP is per-video so the extra "
        "candidates cost ~1s/query. Caveat: matched_count/N saturates as candidate density rises "
        "(a synthetic bed whose gold gaps exceed trake_time_max got WORSE at 200, because only "
        "wrong videos could complete a chain) - if a real query ever shows that, weight the score "
        "by per-event similarity instead of lowering this back.",
    )
    trake_variant_budget: int = Field(
        default=25,
        description="How many of the 100 submitted TRAKE rows may hold alternative frame "
        "combinations of an already-listed video instead of a new video. Only the best row "
        "counts and each event slot is scored on its own, so extra combinations of a correct "
        "video are free upside; measured 2026-07-25, the candidate lists allowed 0.433 on the "
        "real bed while the single DP row scored 0.233. Spent from the top video downwards, so "
        "the rest of the list still covers one video each.",
    )
    trake_variant_per_video: int = Field(
        default=5,
        description="Caps how many of trake_variant_budget a single video may take before the "
        "loop moves to the next video (see sequence_aggregator.aggregate_sequences). Spending "
        "the whole shared budget on the top 1-2 videos (uncapped) buries a correct-but-lower-"
        "ranked video's own row deep in the 100 rows, costing real BTC bucket credit. Measured "
        "2026-08-09 on the 4-query TRAKE bed with the real BTC fractional scorer (not raw rank): "
        "m in {3,5,10} score identically (a flat plateau) and beat m=25 (uncapped) on every "
        "query, strictly on one; m=0 or m<3 measured WORSE than uncapped because it starves "
        "variant rows a query needed to reach its best frame combination. 5 is the plateau's "
        "center, not a measured optimum - don't re-tune around it without a bigger bed.",
    )
    trake_time_min: float = Field(default=1.0, description="min seconds between matched events")
    trake_time_max: float = Field(default=60.0, description="max seconds between matched events")
    trake_decay_alpha: float = Field(
        default=0.01,
        description="Temporal-proximity boost for the TRAKE chain (paper2 λ=e^-αΔt). "
        "0 = off; >0 makes the DP prefer temporally tighter event sequences in the "
        "sim tie-break (matched_count / R-score unchanged). 0.01 ≈ -1%/s.",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
