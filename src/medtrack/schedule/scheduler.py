"""Lịch uống thuốc theo cửa sổ thời gian (ví dụ 08:00 ± 30 phút).

Quy tắc (đặc tả mục 10): hết cửa sổ mà FSM vẫn IDLE (không có phiên nào bắt đầu trong cửa sổ)
thì phát sự kiện MISSED. Vòng lặp chính gọi ``session_started(t)`` khi FSM rời IDLE và ``tick(t)``
định kỳ. Cửa sổ đã kết thúc TRƯỚC khi bộ lập lịch khởi động không bị báo MISSED (không biết gì
về khoảng thời gian đó). Mọi thời điểm là datetime có múi giờ; lịch tính theo ``schedule.timezone``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from medtrack.config import ScheduleConfig


@dataclass
class DoseSlot:
    """Một cửa sổ uống thuốc cụ thể trong một ngày."""

    name: str
    day: date
    start: datetime
    end: datetime
    started: bool = False
    missed_emitted: bool = False

    @property
    def key(self) -> str:
        return f"{self.day.isoformat()}_{self.name}"

    def contains(self, t: datetime) -> bool:
        return self.start <= t <= self.end


class DoseScheduler:
    """Theo dõi các cửa sổ uống thuốc và phát hiện liều bị bỏ lỡ."""

    def __init__(self, cfg: ScheduleConfig, started_at: datetime) -> None:
        if started_at.tzinfo is None:
            raise ValueError("started_at phải có múi giờ")
        self.cfg = cfg
        self.tz = ZoneInfo(cfg.timezone)
        self.started_at = started_at
        self._slots: dict[str, DoseSlot] = {}

    def _slots_for(self, day: date) -> list[DoseSlot]:
        out = []
        for w in self.cfg.windows:
            hh, mm = (int(v) for v in w.time.split(":"))
            center = datetime.combine(day, time(hh, mm), tzinfo=self.tz)
            tol = timedelta(minutes=w.tolerance_min)
            slot = DoseSlot(w.name, day, center - tol, center + tol)
            out.append(self._slots.setdefault(slot.key, slot))
        return out

    def slots_around(self, t: datetime) -> list[DoseSlot]:
        """Các cửa sổ của hôm trước, hôm nay, hôm sau (theo múi giờ lịch) quanh ``t``."""
        d = t.astimezone(self.tz).date()
        return [s for k in (-1, 0, 1) for s in self._slots_for(d + timedelta(days=k))]

    def active_slot(self, t: datetime) -> DoseSlot | None:
        """Cửa sổ đang mở tại ``t`` (nếu có)."""
        return next((s for s in self.slots_around(t) if s.contains(t)), None)

    def session_started(self, t: datetime) -> DoseSlot | None:
        """Ghi nhận một phiên bắt đầu (FSM rời IDLE); trả cửa sổ tương ứng hoặc None."""
        slot = self.active_slot(t)
        if slot is not None:
            slot.started = True
        return slot

    def tick(self, t: datetime) -> list[DoseSlot]:
        """Các cửa sổ vừa hết hạn mà không có phiên nào (mỗi cửa sổ chỉ trả về một lần)."""
        if t.tzinfo is None:
            raise ValueError("t phải có múi giờ")
        due = []
        for s in self.slots_around(t):
            if t > s.end and s.end > self.started_at and not s.started and not s.missed_emitted:
                s.missed_emitted = True
                due.append(s)
        return sorted(due, key=lambda s: s.end)
