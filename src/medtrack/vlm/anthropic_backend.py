"""AnthropicBackend: gọi Claude qua Messages API (SDK ``anthropic``).

Chỉ tạo được khi VLM được bật trong cấu hình VÀ biến môi trường ``vlm.api_key_env`` có giá trị;
khóa không bao giờ đọc từ tệp cấu hình. Ảnh gửi dạng base64 JPEG (đã làm mờ mặt nếu bật).

Đối chiếu SDK ``anthropic`` 2.20 (Messages.create): tham số ``model``, ``max_tokens``, ``system``,
``messages``, ``timeout``; khối ảnh ``{"type": "image", "source": {"type": "base64",
"media_type": "image/jpeg", "data": ...}}``; ``usage.input_tokens/output_tokens``.
Bản SDK này KHÔNG có tham số ``temperature`` nên ``vlm.temperature`` không được gửi.
"""

from __future__ import annotations

import base64
import os
from typing import Any

from medtrack.config import VLMConfig
from medtrack.vlm.base import RawResponse, VLMBackend, VLMUnavailableError


class AnthropicBackend(VLMBackend):
    """Backend Claude; ``client`` dùng để tiêm bản giả trong test."""

    name = "anthropic"

    def __init__(self, cfg: VLMConfig, client: Any | None = None) -> None:
        super().__init__(cfg)
        if client is None:
            if not cfg.enabled:
                raise VLMUnavailableError("VLM đang tắt (vlm.enabled = false)")
            key = os.environ.get(cfg.api_key_env, "").strip()
            if not key:
                raise VLMUnavailableError(f"Chưa đặt biến môi trường {cfg.api_key_env}")
            try:
                import anthropic
            except ImportError as exc:
                raise VLMUnavailableError("Thiếu thư viện: pip install -e '.[vlm]'") from exc
            client = anthropic.Anthropic(api_key=key, timeout=cfg.timeout_sec, max_retries=0)
        self.client = client

    def _complete(self, images: list[bytes], system: str, prompt: str) -> RawResponse:
        content: list[dict[str, Any]] = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": base64.standard_b64encode(img).decode("ascii"),
                },
            }
            for img in images
        ]
        content.append({"type": "text", "text": prompt})
        resp = self.client.messages.create(
            model=self.cfg.model,
            max_tokens=self.cfg.max_tokens,
            system=system,
            messages=[{"role": "user", "content": content}],
            timeout=self.cfg.timeout_sec,
        )
        text = "".join(
            getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text"
        )
        usage = getattr(resp, "usage", None)
        return RawResponse(
            text=text,
            input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
        )
