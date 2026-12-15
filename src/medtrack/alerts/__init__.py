"""Cảnh báo: điều phối + giới hạn tần suất (console, Telegram).

Chỉ cảnh báo các kết luận trong ``alerts.alert_outcomes``. Giới hạn chung cho mọi kênh:
cách nhau ít nhất ``min_interval_sec`` và tối đa ``max_per_hour`` cảnh báo trong 60 phút trượt.
Cảnh báo bị chặn vẫn được đếm (``suppressed``) để báo cáo, không bị mất im lặng.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Protocol

from medtrack.config import AlertsConfig
from medtrack.schemas import SessionEvent

log = logging.getLogger(__name__)

DISCLAIMER = "Đây là ước lượng tự động, không phải chẩn đoán."


class AlertSink(Protocol):
    """Một kênh cảnh báo."""

    name: str

    def send(self, text: str) -> None: ...


class RateLimiter:
    """min_interval_sec giữa hai lần + tối đa max_per_hour trong cửa sổ 3600 s trượt."""

    def __init__(self, min_interval_sec: float, max_per_hour: int) -> None:
        self.min_interval = min_interval_sec
        self.max_per_hour = max_per_hour
        self._sent: deque[float] = deque()

    def allow(self, now: float) -> bool:
        """True và ghi nhận nếu được phép gửi tại thời điểm ``now`` (giây)."""
        while self._sent and now - self._sent[0] >= 3600.0:
            self._sent.popleft()
        if self._sent and now - self._sent[-1] < self.min_interval:
            return False
        if len(self._sent) >= self.max_per_hour:
            return False
        self._sent.append(now)
        return True


def format_alert(event: SessionEvent) -> str:
    """Nội dung cảnh báo: mô tả «ước lượng» của sự kiện + lời nhắc không phải chẩn đoán."""
    return f"{event.describe()}. {DISCLAIMER}"


class AlertDispatcher:
    """Lọc theo kết luận, giới hạn tần suất, gửi tới mọi kênh; lỗi một kênh không chặn kênh khác."""

    def __init__(
        self,
        cfg: AlertsConfig,
        sinks: list[AlertSink],
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.cfg = cfg
        self.sinks = sinks
        self.clock = clock or (lambda: datetime.now(UTC))
        self.limiter = RateLimiter(cfg.min_interval_sec, cfg.max_per_hour)
        self.sent = 0
        self.suppressed = 0
        self.errors: list[str] = []

    def dispatch(self, event: SessionEvent) -> bool:
        """True nếu đã gửi; False nếu không cần cảnh báo hoặc bị giới hạn tần suất."""
        if event.outcome not in self.cfg.alert_outcomes:
            return False
        if not self.limiter.allow(self.clock().timestamp()):
            self.suppressed += 1
            log.info("Cảnh báo cho %s bị giới hạn tần suất", event.session_id)
            return False
        text = format_alert(event)
        for sink in self.sinks:
            try:
                sink.send(text)
            except Exception as exc:  # một kênh lỗi không làm hỏng cả vòng lặp
                self.errors.append(f"{sink.name}: {exc}")
                log.warning("Gửi cảnh báo qua %s thất bại: %s", sink.name, exc)
        self.sent += 1
        return True


def build_sinks(cfg: AlertsConfig) -> list[AlertSink]:
    """Các kênh theo cấu hình (Telegram cần biến môi trường; thiếu thì báo lỗi rõ)."""
    from medtrack.alerts.console import ConsoleAlert
    from medtrack.alerts.telegram import TelegramAlert

    sinks: list[AlertSink] = []
    if cfg.console_enabled:
        sinks.append(ConsoleAlert())
    if cfg.telegram_enabled:
        sinks.append(TelegramAlert.from_env(cfg))
    return sinks
