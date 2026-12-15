"""Xử lý dữ liệu thiếu theo nhóm: giữ giá trị cũ ≤ hold với trọng số suy giảm, rồi về 0 + mask 0.

Bản theo lô (mảng) dùng cho bộ sinh dữ liệu tổng hợp và test; GĐ 2 sẽ thêm bản streaming
dùng cùng quy tắc.
"""

from __future__ import annotations

import numpy as np


def apply_hold_decay(
    values: np.ndarray, visible: np.ndarray, hold_frames: int
) -> tuple[np.ndarray, np.ndarray]:
    """Áp quy tắc giữ-suy-giảm cho một nhóm đặc trưng.

    Args:
        values: mảng (T, d) giá trị khi nhóm quan sát được (khung không thấy thì bỏ qua).
        visible: mảng bool (T,) nhóm có quan sát được ở từng khung hay không.
        hold_frames: số khung tối đa được giữ (tuổi < hold_frames thì còn giữ).

    Returns:
        (values_out, mask) với mask (T,) uint8. Khi mask = 0, values_out = 0.
    """
    n = len(visible)
    out = np.zeros_like(values)
    mask = np.zeros(n, dtype=np.uint8)
    last: np.ndarray | None = None
    age = 0
    for t in range(n):
        if visible[t]:
            last = values[t]
            age = 0
            out[t] = values[t]
            mask[t] = 1
        else:
            age += 1
            if last is not None and age < hold_frames:
                out[t] = last * (1.0 - age / hold_frames)
                mask[t] = 1
    return out, mask


class GroupHold:
    """Giữ-suy-giảm dạng streaming cho một nhóm đặc trưng; cùng quy tắc với ``apply_hold_decay``.

    Gọi ``update(values)`` mỗi khung; ``values=None`` nghĩa là nhóm không quan sát được.
    """

    def __init__(self, dim: int, hold_frames: int) -> None:
        self.dim = dim
        self.hold_frames = hold_frames
        self.reset()

    def reset(self) -> None:
        """Xóa trạng thái (bắt đầu clip mới)."""
        self._last: np.ndarray | None = None
        self._age = 0

    def update(self, values: np.ndarray | None) -> tuple[np.ndarray, int]:
        """Trả về (giá trị đầu ra, mask 0/1)."""
        if values is not None:
            self._last = np.asarray(values, dtype=np.float64).copy()
            self._age = 0
            return self._last.copy(), 1
        self._age += 1
        if self._last is not None and self._age < self.hold_frames:
            return self._last * (1.0 - self._age / self.hold_frames), 1
        return np.zeros(self.dim), 0
