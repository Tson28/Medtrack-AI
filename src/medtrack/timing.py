"""Đo độ trễ từng khối của đường ống (đọc video, YOLO, MediaPipe, đặc trưng, ...)."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StageStats:
    """Thống kê độ trễ của một khối (mili-giây)."""

    name: str
    count: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    max_ms: float


class StageTimer:
    """Gom thời gian theo tên khối. Bỏ ``warmup`` mẫu đầu của mỗi khối khỏi thống kê.

    Dùng ``time.perf_counter`` (đơn điệu). Khối chưa có mẫu nào sau warmup thì không có thống kê.
    """

    def __init__(self, warmup: int = 0) -> None:
        self.warmup = warmup
        self._samples: dict[str, list[float]] = defaultdict(list)

    @contextmanager
    def time(self, name: str) -> Iterator[None]:
        """Đo thời gian thực thi của khối lệnh bên trong."""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, (time.perf_counter() - t0) * 1000.0)

    def add(self, name: str, ms: float) -> None:
        """Ghi một mẫu thời gian (ms) cho khối ``name``."""
        self._samples[name].append(float(ms))

    def stats(self) -> list[StageStats]:
        """Thống kê từng khối theo thứ tự xuất hiện lần đầu."""
        out: list[StageStats] = []
        for name, vals in self._samples.items():
            kept = vals[self.warmup :]
            if not kept:
                continue
            arr = np.asarray(kept)
            out.append(
                StageStats(
                    name,
                    len(arr),
                    float(arr.mean()),
                    float(np.percentile(arr, 50)),
                    float(np.percentile(arr, 95)),
                    float(arr.max()),
                )
            )
        return out

    def format_table(self) -> str:
        """Bảng độ trễ dạng văn bản."""
        rows = [f"{'khối':<14}{'n':>7}{'mean':>10}{'p50':>10}{'p95':>10}{'max':>10}   (ms)"]
        for s in self.stats():
            rows.append(
                f"{s.name:<14}{s.count:>7}{s.mean_ms:>10.2f}{s.p50_ms:>10.2f}"
                f"{s.p95_ms:>10.2f}{s.max_ms:>10.2f}"
            )
        return "\n".join(rows)
