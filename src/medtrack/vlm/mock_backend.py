"""MockBackend cho test và chạy thử: trả JSON cố định hoặc ngẫu nhiên có seed, không gọi mạng.

``fail_first`` = số lần đầu trả câu trả lời SAI định dạng (để kiểm tra cơ chế thử lại).
Kết quả của MockBackend không mang thông tin gì về video; mọi bản ghi lý do đều bắt đầu bằng "MOCK".
"""

from __future__ import annotations

import json
from typing import Any, Literal

import numpy as np

from medtrack.config import VLMConfig
from medtrack.schemas import DifficultyFlag
from medtrack.vlm.base import RawResponse, VLMBackend

DEFAULT_FIXED: dict[str, Any] = {
    "pill_taken": True,
    "water_drunk": True,
    "difficulty_signs": [],
    "confidence": 0.7,
    "reason": "MOCK: kết quả cố định, không phân tích ảnh",
}


class MockBackend(VLMBackend):
    """VLM giả lập."""

    name = "mock"

    def __init__(
        self,
        cfg: VLMConfig,
        mode: Literal["fixed", "random"] = "fixed",
        fixed: dict[str, Any] | None = None,
        fail_first: int = 0,
        raise_first: int = 0,
    ) -> None:
        super().__init__(cfg)
        self.mode = mode
        self.fixed = dict(DEFAULT_FIXED if fixed is None else fixed)
        self.fail_first = fail_first
        self.raise_first = raise_first
        self.rng = np.random.default_rng(cfg.mock_seed)
        self.n_calls = 0
        self.last_prompt = ""
        self.last_n_images = 0

    def _payload(self) -> dict[str, Any]:
        if self.mode == "fixed":
            return self.fixed
        r = self.rng
        flags = [f.value for f in DifficultyFlag if r.random() < 0.1]
        return {
            "pill_taken": bool(r.random() < 0.7),
            "water_drunk": bool(r.random() < 0.7),
            "difficulty_signs": flags,
            "confidence": round(float(r.uniform(0.3, 0.95)), 3),
            "reason": "MOCK: kết quả ngẫu nhiên có seed",
        }

    def _complete(self, images: list[bytes], system: str, prompt: str) -> RawResponse:
        self.n_calls += 1
        self.last_prompt = prompt
        self.last_n_images = len(images)
        if self.n_calls <= self.raise_first:
            raise ConnectionError("MOCK: lỗi mạng giả lập")
        if self.n_calls <= self.raise_first + self.fail_first:
            text = "Tôi nghĩ người này đã uống thuốc."  # cố ý sai định dạng
        else:
            text = json.dumps(self._payload(), ensure_ascii=False)
        return RawResponse(text=text, input_tokens=len(prompt) // 4, output_tokens=len(text) // 4)
