"""LRU cache for VLM responses, keyed on (image bytes, prompt).

VLM calls are the dominant cost of rerank/Q&A; replaying an eval set re-asks the
same (image, prompt) pairs. A bounded LRU keyed on a SHA-256 of the image bytes
plus the prompt amortizes that cost across runs.
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict


class VlmCache:
    """Bounded LRU mapping (image, prompt) → response text."""

    def __init__(self, capacity: int = 5000) -> None:
        self._capacity = capacity
        self._store: OrderedDict[str, str] = OrderedDict()

    @staticmethod
    def key(image_bytes: bytes, prompt: str) -> str:
        digest = hashlib.sha256()
        digest.update(image_bytes)
        digest.update(b"\x00")
        digest.update(prompt.encode("utf-8"))
        return digest.hexdigest()

    def get(self, key: str) -> str | None:
        if key not in self._store:
            return None
        self._store.move_to_end(key)
        return self._store[key]

    def put(self, key: str, value: str) -> None:
        self._store[key] = value
        self._store.move_to_end(key)
        if len(self._store) > self._capacity:
            self._store.popitem(last=False)
