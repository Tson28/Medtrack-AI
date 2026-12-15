"""Đọc video và lấy mẫu khung hình theo THỜI GIAN (mặc định 20 FPS).

Khung thứ k lấy mẫu là khung gốc gần nhất với thời điểm k / target_fps. Nếu video gốc chậm hơn
target_fps thì dùng mọi khung (không nhân bản khung) và ``effective_fps`` = FPS gốc.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


class VideoError(RuntimeError):
    """Không mở/đọc được video."""


@dataclass(frozen=True)
class SampledFrame:
    """Một khung đã lấy mẫu."""

    index: int  # chỉ số khung lấy mẫu k
    native_index: int  # chỉ số khung trong video gốc
    timestamp_sec: float  # native_index / native_fps (thời điểm thật)
    frame_bgr: np.ndarray  # (H, W, 3) uint8


@dataclass(frozen=True)
class VideoInfo:
    """Thông tin video."""

    native_fps: float
    fps_declared: bool  # False nếu tệp không khai báo FPS hợp lệ và phải dùng giá trị giả định
    effective_fps: float
    n_native_frames: int | None
    width: int
    height: int


def _native_index(k: int, step: float) -> int:
    """Khung gốc gần nhất với mẫu thứ k; hòa (x.5) thì lấy khung SAU (làm tròn nửa lên)."""
    return math.floor(k * step + 0.5)


def native_indices_for_sampling(native_fps: float, target_fps: float, n: int) -> list[int]:
    """Chỉ số khung gốc được chọn cho ``n`` mẫu đầu (hàm thuần, để test)."""
    step = max(1.0, native_fps / target_fps)
    return [_native_index(k, step) for k in range(n)]


def probe_video(path: str | Path, target_fps: float, assume_native_fps: float) -> VideoInfo:
    """Đọc siêu dữ liệu video; ném VideoError nếu không mở được."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoError(f"Không mở được video: {path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        declared = math.isfinite(fps) and fps > 0
        if not declared:
            log.warning("Video không khai báo FPS hợp lệ; giả định %.1f FPS", assume_native_fps)
            fps = assume_native_fps
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return VideoInfo(
            native_fps=fps,
            fps_declared=declared,
            effective_fps=min(target_fps, fps),
            n_native_frames=n if n > 0 else None,
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
    finally:
        cap.release()


def iter_sampled_frames(
    path: str | Path,
    target_fps: float,
    assume_native_fps: float = 30.0,
    max_frames: int | None = None,
) -> Iterator[SampledFrame]:
    """Sinh các khung đã lấy mẫu theo thời gian từ file video.

    Dùng ``grab()`` để bỏ qua khung không cần giải mã đầy đủ. Khung đọc lỗi giữa chừng thì dừng.
    """
    import cv2

    info = probe_video(path, target_fps, assume_native_fps)
    if info.effective_fps < target_fps:
        log.warning(
            "Video %.2f FPS thấp hơn mục tiêu %.2f: dùng mọi khung, effective_fps = %.2f",
            info.native_fps,
            target_fps,
            info.effective_fps,
        )
    step = max(1.0, info.native_fps / target_fps)
    cap = cv2.VideoCapture(str(path))
    try:
        k = 0
        idx = -1
        next_idx = 0
        while max_frames is None or k < max_frames:
            if not cap.grab():
                break
            idx += 1
            if idx < next_idx:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                break
            yield SampledFrame(k, idx, idx / info.native_fps, frame)
            k += 1
            next_idx = _native_index(k, step)
    finally:
        cap.release()
