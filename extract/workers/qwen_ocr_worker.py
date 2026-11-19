#!/usr/bin/env python3
"""Re-read on-screen Vietnamese text with a Qwen VLM, on the keyframes Paddle says carry text.

Why this exists
---------------
``build_ocr_channel_fullcorpus.py`` turns the LLandMark bundle into full-corpus OCR, but that
text is **100% toneless** (measured: 0/205 records carry a diacritic) and noisy — "NGH! LUAN"
for "NGHỊ LUẬN", "Thdi" for "Thời". The ``ocr_text`` index analyzer keeps accents, so toneless
text cannot match an accented Vietnamese query at all: "Bien Dong" and "Biển Đông" analyze to
different tokens. Restoring tones with nano-TC is the other option and it mangles exactly the
proper nouns a query names, so a VLM that reads accented Vietnamese directly is the arm worth
having.

The cheap channel decides WHERE to spend the expensive one: only keyframes that Paddle found
text on get sent, which is 254,697 of the corpus rather than every keyframe. ``text_raw`` keeps
the Paddle string on each record so the raw-vs-Qwen ablation stays available afterwards.

Resume is per video: a finished ``<vid>.jsonl`` is skipped, matching how the rest of the
extract dir already works, so a long run can be interrupted and restarted without a ledger.

Run
  # smoke: 2 videos of one group, few frames each, and print the rate
  python extract/workers/qwen_ocr_worker.py --raw-dir <paddle_dir> --out-dir <out> \
      --slice L25 --limit-videos 2 --limit-frames 8
  # a whole group
  python extract/workers/qwen_ocr_worker.py --raw-dir <paddle_dir> --out-dir <out> --slice L25
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval" / "ocr_pilot"))

# Prompt is deliberately NOT json: a JSON wrapper adds a parse failure mode that silently
# drops a page of text, and there is only one field to return.
OCR_PROMPT = (
    "Đọc TOÀN BỘ chữ nhìn thấy được trong ảnh (biển hiệu, ticker, slide, phụ đề, logo, bảng "
    "biểu) — MỌI ngôn ngữ, kể cả tiếng Anh, và kể cả số, công thức, ký hiệu toán học. "
    "Chữ tiếng Việt thì GIỮ NGUYÊN dấu. Mỗi dòng chữ trên một dòng riêng, theo thứ tự từ trên "
    "xuống. KHÔNG mô tả hình ảnh, KHÔNG giải thích, KHÔNG thêm chữ nào không có trong ảnh. "
    "Nếu ảnh hoàn toàn không có chữ nào, trả về đúng một dấu gạch ngang: -"
)
# The first draft said "chữ tiếng Việt" and Qwen obeyed it: frames whose text was an English
# or maths slide came back empty, and a maths slide is exactly what bs-p2-21-qa needs to be
# found by. Restricting the language is what loses the discriminating text, not what cleans it.


def backend(name: str) -> dict:
    """One entry from the shared ocr_pilot backend registry, so keys/urls live in one place."""
    import vision_4backend_vn_text_eval as V  # noqa: PLC0415 (path set above)

    for b in V._backends():
        if b["name"] == name:
            if not b["key"]:
                raise SystemExit(f"[abort] thieu API key cho backend {name}")
            return b
    raise SystemExit(f"[abort] khong co backend {name}")


def keyframe_jpg(video_id: str, frame_idx: int) -> Path | None:
    """Keyframe image for a (video, frame_idx), or None when it is not a keyframe / has no file.

    frame_idx -> keyframe seq comes from the cached map-keyframes reader the submission builder
    already uses, so this needs no in-memory corpus and no second copy of the CSV parsing.
    """
    sys.path.insert(0, str(ROOT / "scripts"))
    from keyframe_neighbor_expansion import _seq_by_frame  # noqa: PLC0415

    from app.repository.local_clip_repository import keyframe_jpg_path  # noqa: PLC0415

    seq = _seq_by_frame(video_id).get(int(frame_idx))
    if seq is None:
        return None
    p = keyframe_jpg_path(video_id, seq)
    return p if p.is_file() else None


def read_text(b: dict, jpg: Path, timeout: float = 120.0) -> tuple[str | None, int, str]:
    """(text, completion_tokens, error). ``text`` None on failure so a miss is never stored as ''."""
    img = base64.b64encode(jpg.read_bytes()).decode("ascii")
    payload = {
        "model": b["model"], "temperature": 0.0,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + img}},
            {"type": "text", "text": OCR_PROMPT},
        ]}],
        **b.get("extra", {}),
    }
    for attempt in range(2):
        try:
            r = requests.post(b["url"], headers={"Authorization": "Bearer " + b["key"]},
                              json=payload, timeout=timeout)
            if r.status_code != 200:
                if r.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                    time.sleep(3.0)
                    continue
                return None, 0, f"HTTP {r.status_code}: {r.text[:90]}"
            data = r.json()
            txt = (data["choices"][0]["message"]["content"] or "").strip()
            used = int((data.get("usage") or {}).get("completion_tokens") or 0)
            return ("" if txt == "-" else txt), used, ""
        except Exception as exc:  # noqa: BLE001
            if attempt == 0:
                time.sleep(3.0)
                continue
            return None, 0, f"{type(exc).__name__}: {exc}"
    return None, 0, "retry exhausted"


def load_raw(path: Path, limit_frames: int) -> list[dict]:
    """Paddle records for one video: which keyframes carry text, and what it said."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("frame_idx") is not None:
                rows.append(r)
    rows.sort(key=lambda r: r["frame_idx"])
    if limit_frames:
        step = max(1, len(rows) // limit_frames)  # spread the sample over the video, not the head
        rows = rows[::step][:limit_frames]
    return rows


def run_video(b: dict, raw_path: Path, out_path: Path, limit_frames: int,
              workers: int) -> tuple[int, int, int]:
    """(n_ok, n_fail, tokens) for one video; writes out_path only when at least one frame read."""
    rows = load_raw(raw_path, limit_frames)
    vid = raw_path.stem
    jobs = [(r, keyframe_jpg(vid, int(r["frame_idx"]))) for r in rows]
    missing = [r for r, p in jobs if p is None]
    jobs = [(r, p) for r, p in jobs if p is not None]

    out: list[dict] = []
    n_fail = tokens = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(read_text, b, p): r for r, p in jobs}
        for fut, r in futs.items():
            txt, used, err = fut.result()
            tokens += used
            if txt is None:
                n_fail += 1
                continue
            out.append({"video_id": vid, "frame_idx": int(r["frame_idx"]), "text": txt,
                        "text_raw": r.get("text_raw") or r.get("text") or "",
                        "ocr_source": b["model"]})
    out.sort(key=lambda r: r["frame_idx"])
    if out:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out),
                            encoding="utf-8")
    if missing:
        print(f"    [!] {len(missing)} frame khong co JPG (bo qua)")
    return len(out), n_fail, tokens


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", required=True, help="dir chua <vid>.jsonl cua Paddle (build_ocr_channel_fullcorpus)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--backend", default="qwen_maas", help="qwen_maas | aibox_qwen | shopaikey")
    ap.add_argument("--slice", default="", help="tien to video-id, vd L25,L26; rong = tat ca")
    ap.add_argument("--limit-videos", type=int, default=0)
    ap.add_argument("--limit-frames", type=int, default=0, help="lay mau N frame RAI DEU moi video")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    b = backend(a.backend)
    raw_dir, out_dir = Path(a.raw_dir), Path(a.out_dir)
    prefixes = tuple(s.strip() for s in a.slice.split(",") if s.strip())
    files = sorted(p for p in raw_dir.glob("*.jsonl")
                   if not prefixes or p.stem.startswith(prefixes))
    todo = [p for p in files if not (out_dir / p.name).is_file()]  # resume: da xong thi bo
    if a.limit_videos:
        todo = todo[: a.limit_videos]
    print(f"backend {a.backend} ({b['model']}) · {len(files)} video khop slice · "
          f"{len(todo)} con phai lam · workers={a.workers}")

    t0 = time.time()
    tot_ok = tot_fail = tot_tok = 0
    for i, p in enumerate(todo, 1):
        n_ok, n_fail, tok = run_video(b, p, out_dir / p.name, a.limit_frames, a.workers)
        tot_ok += n_ok
        tot_fail += n_fail
        tot_tok += tok
        el = time.time() - t0
        rate = tot_ok / el if el else 0.0
        print(f"  [{i}/{len(todo)}] {p.stem:<12} doc={n_ok:<5} loi={n_fail:<4} "
              f"{rate:.2f} anh/s  ({el:.0f}s)")

    el = max(1e-9, time.time() - t0)
    print(f"\n{tot_ok} anh doc duoc · {tot_fail} loi · {tot_tok:,} completion token · {el:.0f}s")
    if tot_ok:
        print(f"nhip do: {tot_ok / el:.2f} anh/s = {tot_ok / el * 3600:,.0f} anh/gio · "
              f"{tot_tok / tot_ok:.0f} token/anh")
        print(f"=> 254,697 anh toan corpus ~ {254697 / (tot_ok / el) / 3600:.1f} gio, "
              f"~{254697 * tot_tok / tot_ok / 1e6:.1f}M completion token")
    return 0 if tot_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
