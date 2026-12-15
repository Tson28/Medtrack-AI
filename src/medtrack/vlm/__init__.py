"""Xác minh bằng VLM cho ca mơ hồ (tắt mặc định)."""

from __future__ import annotations

from medtrack.config import VLMConfig
from medtrack.vlm.base import VLMBackend, VLMUnavailableError


def build_backend(cfg: VLMConfig, mock: bool = False) -> VLMBackend | None:
    """Backend theo cấu hình; None khi VLM tắt. ``mock=True`` (cờ --mock-vlm) ép MockBackend."""
    if mock:
        from medtrack.vlm.mock_backend import MockBackend

        return MockBackend(cfg)
    if not cfg.enabled:
        return None
    if cfg.backend == "mock":
        from medtrack.vlm.mock_backend import MockBackend

        return MockBackend(cfg)
    from medtrack.vlm.anthropic_backend import AnthropicBackend

    return AnthropicBackend(cfg)


__all__ = ["VLMBackend", "VLMUnavailableError", "build_backend"]
