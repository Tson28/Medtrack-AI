"""Cửa sổ trượt (mặc định 50 khung = 2,5 s, bước 10 khung = 0,5 s) + đặc trưng dẫn xuất.

Đặc trưng dẫn xuất theo cửa sổ (không thuộc vector khung):
    chin_energy   : độ lệch chuẩn của ``chin_vy`` trên các khung có face mask = 1
    pitch_energy  : độ lệch chuẩn vận tốc ``head_pitch`` (độ/giây) trên các cặp khung liên tiếp
                    cùng có face mask = 1
    pill_frac     : tỉ lệ khung có ``pill_conf`` > ngưỡng

Nhãn cửa sổ = nhãn đa số của các khung trong cửa sổ (hòa thì lấy nhãn khung cuối nếu nằm trong số
hòa, nếu không lấy nhãn có chỉ số nhỏ nhất). ``purity`` là tỉ lệ nhãn đa số; cửa sổ có
``purity < windowing.min_majority_ratio`` bị đánh dấu ``noisy`` (nhãn nhiễu ở biên giữa hai đoạn).
Chỉ phát cửa sổ ĐẦY ĐỦ; clip ngắn hơn một cửa sổ cho ra lô rỗng.
"""

from __future__ import annotations

import numpy as np

from medtrack.config import AppConfig
from medtrack.features.spec import FEATURE_INDEX, NUM_FEATURES, NUM_INPUT_DIMS, NUM_MASKS
from medtrack.schemas import NUM_ACTIONS, WindowBatch

DERIVED_NAMES: tuple[str, ...] = ("chin_energy", "pitch_energy", "pill_frac")
_FACE_MASK_COL = NUM_FEATURES + 1  # cột mask face_ok trong vector mô hình


def window_starts(n_frames: int, size: int, stride: int) -> np.ndarray:
    """Chỉ số khung bắt đầu của mọi cửa sổ đầy đủ."""
    if n_frames < size:
        return np.zeros(0, dtype=np.int64)
    return np.arange(0, n_frames - size + 1, stride, dtype=np.int64)


def derived_for_window(window: np.ndarray, fps: float, pill_conf_threshold: float) -> np.ndarray:
    """Đặc trưng dẫn xuất (theo ``DERIVED_NAMES``) của một cửa sổ (T, NUM_INPUT_DIMS)."""
    face_ok = window[:, _FACE_MASK_COL] > 0.5
    chin = window[face_ok, FEATURE_INDEX["chin_vy"]]
    chin_energy = float(np.std(chin)) if chin.size >= 2 else 0.0

    pitch = window[:, FEATURE_INDEX["head_pitch"]]
    both = face_ok[1:] & face_ok[:-1]
    vel = np.diff(pitch)[both] * fps
    pitch_energy = float(np.std(vel)) if vel.size >= 2 else 0.0

    pill_frac = float(np.mean(window[:, FEATURE_INDEX["pill_conf"]] > pill_conf_threshold))
    return np.array([chin_energy, pitch_energy, pill_frac], dtype=np.float64)


def majority_label(labels: np.ndarray) -> tuple[int, float]:
    """(nhãn đa số, độ thuần) của một đoạn nhãn khung."""
    counts = np.bincount(labels.astype(np.int64), minlength=NUM_ACTIONS)
    top = counts.max()
    tied = np.flatnonzero(counts == top)
    last = int(labels[-1])
    label = last if last in tied else int(tied[0])
    return label, float(top) / len(labels)


def make_windows(
    features: np.ndarray,
    masks: np.ndarray,
    cfg: AppConfig,
    labels: np.ndarray | None = None,
    clip_id: str = "",
    subject_id: str = "",
    fps: float | None = None,
    drop_noisy: bool = False,
) -> WindowBatch:
    """Cắt một clip thành các cửa sổ trượt.

    Args:
        features: (T, NUM_FEATURES).
        masks: (T, NUM_MASKS).
        cfg: cấu hình (kích thước/bước cửa sổ, ngưỡng).
        labels: nhãn theo khung (T,) hoặc None (suy luận, không có nhãn).
        clip_id, subject_id: gắn vào từng cửa sổ.
        fps: FPS thực tế của chuỗi (mặc định ``cfg.video.fps``), dùng cho ``pitch_energy``.
        drop_noisy: bỏ các cửa sổ nhãn nhiễu (chỉ có tác dụng khi có ``labels``).
    """
    n = features.shape[0]
    if features.shape != (n, NUM_FEATURES) or masks.shape != (n, NUM_MASKS):
        raise ValueError("features phải (T, NUM_FEATURES) và masks phải (T, NUM_MASKS)")
    if labels is not None and labels.shape != (n,):
        raise ValueError("labels phải có dạng (T,)")
    w = cfg.windowing
    fps = float(fps if fps is not None else cfg.video.fps)
    full = np.concatenate([features, masks.astype(features.dtype)], axis=1).astype(np.float32)
    starts = window_starts(n, w.size_frames, w.stride_frames)

    if len(starts):
        view = np.lib.stride_tricks.sliding_window_view(full, w.size_frames, axis=0)
        x = np.ascontiguousarray(view[starts].transpose(0, 2, 1))
    else:
        x = np.zeros((0, w.size_frames, NUM_INPUT_DIMS), dtype=np.float32)

    derived = np.array(
        [derived_for_window(win, fps, w.pill_conf_threshold) for win in x], dtype=np.float64
    ).reshape(len(x), len(DERIVED_NAMES))

    y = purity = noisy = None
    if labels is not None:
        ys, ps = [], []
        for s in starts:
            lab, pur = majority_label(labels[s : s + w.size_frames])
            ys.append(lab)
            ps.append(pur)
        y = np.array(ys, dtype=np.int64)
        purity = np.array(ps, dtype=np.float64)
        noisy = purity < w.min_majority_ratio
        if drop_noisy:
            keep = ~noisy
            x, derived, y, purity, noisy, starts = (
                a[keep] for a in (x, derived, y, purity, noisy, starts)
            )

    b = len(x)
    return WindowBatch(
        x=x,
        y=y,
        clip_ids=[clip_id] * b,
        subject_ids=[subject_id] * b,
        start_frames=starts,
        derived=derived,
        derived_names=list(DERIVED_NAMES),
        purity=purity,
        noisy=noisy,
    )


class StreamingWindower:
    """Gom từng khung thành cửa sổ cho suy luận thời gian thực; cùng kết quả với ``make_windows``.

    ``push`` trả về cửa sổ (T, NUM_INPUT_DIMS) khi đủ ``size_frames`` khung và đúng nhịp ``stride``.
    """

    def __init__(self, cfg: AppConfig) -> None:
        self.size = cfg.windowing.size_frames
        self.stride = cfg.windowing.stride_frames
        self._buf = np.zeros((self.size, NUM_INPUT_DIMS), dtype=np.float32)
        self._count = 0

    def reset(self) -> None:
        """Xóa bộ đệm."""
        self._count = 0

    def push(self, vector: np.ndarray) -> np.ndarray | None:
        """Thêm một vector khung (NUM_INPUT_DIMS,); trả về cửa sổ nếu đến lượt phát."""
        if vector.shape != (NUM_INPUT_DIMS,):
            raise ValueError(f"vector phải có dạng ({NUM_INPUT_DIMS},)")
        self._buf = np.roll(self._buf, -1, axis=0)
        self._buf[-1] = vector
        self._count += 1
        if self._count >= self.size and (self._count - self.size) % self.stride == 0:
            return self._buf.copy()
        return None


def window_probs_to_frames(
    probs: np.ndarray,
    starts: np.ndarray,
    n_frames: int,
    size: int,
    stride: int,
    align: str = "end",
) -> np.ndarray:
    """Gán xác suất cửa sổ cho khung; mỗi cửa sổ phủ ``stride`` khung.

    ``align="end"`` (mặc định, nhân quả): ``stride`` khung MỚI NHẤT của cửa sổ, như khi chạy
    theo luồng. ``align="center"`` (chỉ offline/đánh giá): ``stride`` khung ở GIỮA cửa sổ, khớp
    với nhãn đa số của cửa sổ hơn (nhãn đa số đại diện cho giữa cửa sổ, trễ ~size/2 so với cuối).
    Khung trước cửa sổ đầu / sau cửa sổ cuối nhận xác suất của cửa sổ đầu / cuối.
    """
    n_cls = probs.shape[1] if probs.ndim == 2 else 0
    out = np.zeros((n_frames, n_cls), dtype=np.float64)
    if len(probs) == 0 or n_frames == 0:
        return out
    if align not in ("end", "center"):
        raise ValueError("align phải là end hoặc center")
    off = size - stride if align == "end" else (size - stride) // 2
    first = int(starts[0]) + off
    end = first
    for p, st in zip(probs, starts, strict=True):
        a = int(st) + off
        b = min(n_frames, a + stride)
        out[a:b] = p
        end = b
    out[:first] = probs[0]
    out[end:] = probs[-1]
    return out
