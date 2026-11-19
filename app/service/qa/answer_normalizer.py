"""Answer normalization — pure, no I/O.

VLM answers arrive with stray whitespace, mixed Unicode forms, and occasional
verbosity. We canonicalize to NFC (so Vietnamese diacritics compare equal),
collapse internal whitespace, and cap length — while preserving casing (proper
nouns) and tone marks.
"""
from __future__ import annotations

import unicodedata


def normalize_answer(text: str | None, max_len: int = 100) -> str:
    """NFC-normalize, trim, collapse whitespace, and truncate to ``max_len``."""
    if not text:
        return ""
    normalized = unicodedata.normalize("NFC", text)
    collapsed = " ".join(normalized.split())
    return collapsed[:max_len]
