"""Vietnamese diacritic correction for OCR text — local, free, post-PaddleOCR.

PaddleOCR systematically DROPS Vietnamese tone marks on broadcast overlays
(``Cnh sát ... b pht`` for ``Cảnh sát ... bị phạt``). The A/B (2026-06-07, 6 real
keyframes) showed ``protonx-models/nano-protonx-legal-tc`` (43.7M T5) restores them
near-perfectly on news tickers — substring-CER 0.130 → 0.058, beating GLM-OCR
(0.109) at ~10× the speed and zero API cost. It is the local alternative to the
DeepSeek OCR cleanup step (deepseek_cleanup_worker, "ocr" mode).

Reads the JSONL emitted by paddleocr_worker, appends corrected fields, writes a new
JSONL (originals untouched; idempotent skip-if-exists):
    item  += {"text_corrected": ...}
    record += {"text_concat_corrected": ...}

GUARD (A/B finding): nano-TC OVER-CORRECTS short/garbled scraps (logo fragments,
``Ngọ→Ngô``). Only lines of >= MIN_CORRECT_LEN chars are corrected; shorter items
(channel logos, timestamps) pass through verbatim.

Environment: transformers ~4.46 + tokenizers ~0.20 (the T5 tokenizer fails to load
on transformers 5.x). Model is lazy-loaded so importing this module is cheap.
"""
from __future__ import annotations

import json
from pathlib import Path

from app.core.logger import get_logger

logger = get_logger(__name__)

MODEL_ID = "protonx-models/nano-protonx-legal-tc"
MIN_CORRECT_LEN = 10        # below this, keep raw (logo/timestamp scraps over-correct)
_MAX_INPUT_CHARS = 160      # model context cap
_model = None
_tokenizer = None


def _load_model():
    """Lazy-load nano-protonx-legal-tc (T5 seq2seq). Cached process-wide."""
    global _model, _tokenizer
    if _model is None:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        _tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        _model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
    return _model, _tokenizer


def _should_correct(text: str) -> bool:
    """True for sentence-like lines; False for short logo/timestamp scraps."""
    t = text.strip()
    return len(t) >= MIN_CORRECT_LEN and any(c.islower() for c in t)


def correct_text(text: str) -> str:
    """Restore Vietnamese diacritics on one line (guarded; raw passthrough if short)."""
    if not _should_correct(text):
        return text
    model, tok = _load_model()
    enc = tok(text[:_MAX_INPUT_CHARS], return_tensors="pt", truncation=True, max_length=_MAX_INPUT_CHARS)
    out = model.generate(**enc, max_new_tokens=200, num_beams=4)
    return tok.decode(out[0], skip_special_tokens=True)


def correct_ocr_jsonl(input_jsonl: Path, output_jsonl: Path) -> dict:
    """Correct diacritics across a paddleocr_worker JSONL. Idempotent.

    Returns: {input, output, n_records, n_corrected_lines}.
    """
    input_jsonl = Path(input_jsonl)
    output_jsonl = Path(output_jsonl)
    if not input_jsonl.exists():
        raise FileNotFoundError(f"OCR jsonl not found: {input_jsonl}")
    if output_jsonl.exists():
        n = sum(1 for _ in output_jsonl.open("r", encoding="utf-8"))
        return {"input": str(input_jsonl), "output": str(output_jsonl), "n_records": n, "n_corrected_lines": -1}

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    n_records = 0
    n_corrected = 0
    with input_jsonl.open("r", encoding="utf-8") as fin, output_jsonl.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            n_records += 1
            for item in rec.get("items", []):
                raw = item.get("text", "")
                fixed = correct_text(raw)
                item["text_corrected"] = fixed
                if fixed != raw:
                    n_corrected += 1
            rec["text_concat_corrected"] = " ".join(
                it.get("text_corrected", it.get("text", "")) for it in rec.get("items", [])
            )
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    logger.info("nano-tc ocr correct done", input=str(input_jsonl), records=n_records, corrected=n_corrected)
    return {
        "input": str(input_jsonl),
        "output": str(output_jsonl),
        "n_records": n_records,
        "n_corrected_lines": n_corrected,
    }
