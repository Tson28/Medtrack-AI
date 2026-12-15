"""Cảnh báo Telegram (Bot API ``sendMessage``); token và chat_id chỉ đọc từ biến môi trường.

Giới hạn tần suất nằm ở ``AlertDispatcher`` (dùng chung mọi kênh).
"""

from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Callable

from medtrack.config import AlertsConfig

API_URL = "https://api.telegram.org/bot{token}/sendMessage"

Poster = Callable[[str, bytes, float], int]  # (url, body, timeout) -> HTTP status


def _urllib_post(url: str, body: bytes, timeout: float) -> int:
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - URL cố định https
        return int(resp.status)


class TelegramAlert:
    """Gửi tin nhắn tới một chat; ``post`` tiêm được để test không cần mạng."""

    name = "telegram"

    def __init__(
        self, token: str, chat_id: str, post: Poster | None = None, timeout: float = 10.0
    ) -> None:
        if not token or not chat_id:
            raise ValueError("Thiếu token hoặc chat_id Telegram")
        self._token = token
        self.chat_id = chat_id
        self.post = post or _urllib_post
        self.timeout = timeout

    @classmethod
    def from_env(cls, cfg: AlertsConfig, post: Poster | None = None) -> TelegramAlert:
        token = os.environ.get(cfg.telegram_token_env, "").strip()
        chat = os.environ.get(cfg.telegram_chat_id_env, "").strip()
        if not token or not chat:
            raise ValueError(
                f"Telegram bật nhưng chưa đặt {cfg.telegram_token_env} / {cfg.telegram_chat_id_env}"
            )
        return cls(token, chat, post)

    def __repr__(self) -> str:  # không bao giờ in token
        return f"TelegramAlert(chat_id={self.chat_id!r})"

    def send(self, text: str) -> None:
        body = json.dumps({"chat_id": self.chat_id, "text": text}).encode("utf-8")
        status = self.post(API_URL.format(token=self._token), body, self.timeout)
        if status != 200:
            raise RuntimeError(f"Telegram trả mã {status}")
