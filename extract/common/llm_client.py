"""Thin accessors for vision + text LLM clients used by extraction workers.

Single source of truth lives in app/factory/llm_factory.py. These wrappers
only forward Settings → factory and guarantee fail-fast on missing keys
(per IMP-2 contract already enforced in the factory).
"""
from __future__ import annotations

from app.core.settings import Settings, get_settings
from app.factory.llm_factory import DeepSeekTextClient, LlmFactory, VisionClient


def get_vision_client(settings: Settings | None = None) -> VisionClient:
    """Return a vision client for VQA/rerank (Gemini→Qwen). Raises ValueError if key missing."""
    settings = settings or get_settings()
    factory = LlmFactory(settings)
    client = factory.vision()
    # factory.vision() returns the Protocol type; the concrete type is VisionClient.
    assert isinstance(client, VisionClient)
    return client


def get_caption_client(settings: Settings | None = None) -> VisionClient:
    """Return the CAPTION vision client (qwen3-vl-30b-a3b, api|local per
    vision_serving_mode). Split-role: caption/video-query use this; VQA/rerank use
    get_vision_client (gemini). Raises ValueError if no key/URL configured."""
    settings = settings or get_settings()
    client = LlmFactory(settings).caption_vision()
    assert isinstance(client, VisionClient)
    return client


def get_text_client(settings: Settings | None = None) -> DeepSeekTextClient:
    """Return a DeepSeek text client. Raises ValueError if key missing."""
    settings = settings or get_settings()
    factory = LlmFactory(settings)
    client = factory.text()
    assert isinstance(client, DeepSeekTextClient)
    return client
