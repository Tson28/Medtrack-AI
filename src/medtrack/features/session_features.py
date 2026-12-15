"""Đặc trưng cấp phiên cho mô hình khó nuốt.

Đầu vào của một phiên: đặc trưng khung (T, NUM_FEATURES), mask (T, NUM_MASKS) và chuỗi hành động
theo khung (T,). Chuỗi hành động lấy từ:
    - nhãn thật (``action_source = labels``): như một TCN hoàn hảo; chỉ để kiểm tra đường ống,
      kết quả LẠC QUAN hơn thực tế;
    - dự đoán TCN (``action_source = tcn``): dùng khi đánh giá nghiêm túc, vì lúc chạy thật mô hình
      khó nuốt chỉ thấy dự đoán.

Đếm đoạn: một đoạn hành động chỉ được tính nếu dài ít nhất ``difficulty.min_run_sec`` (lọc rung
của dự đoán). Mọi giá trị hữu hạn; phiên không có hoạt động cho thời lượng 0.

Ghi chú: không có nhãn "nhai" trong 8 lớp, nên ``chewing_flag`` được ước lượng gián tiếp qua
``chin_energy_after_mouth`` (độ lệch chuẩn ``chin_vy`` từ khi thuốc lên miệng tới ngụm nước đầu).
Cờ grimace không tính được từ đặc trưng hiện có (xem ASSUMPTIONS GĐ 0); chỉ VLM gán được.
"""

from __future__ import annotations

import numpy as np

from medtrack.config import AppConfig
from medtrack.features.spec import FEATURE_INDEX, GROUPS, NUM_FEATURES, NUM_MASKS
from medtrack.schemas import ACTION_INDEX

#: Tên và ý nghĩa của từng đặc trưng phiên (thứ tự = cột). 10 cột đầu theo đúng danh sách
#: trong đặc tả (mục 6); các cột sau là bổ sung.
SESSION_FEATURES: tuple[tuple[str, str], ...] = (
    ("num_sips", "số đoạn drink_water"),
    (
        "time_pill_in_mouth_to_end",
        "từ cuối pill_to_mouth đầu tới cuối hành động không-idle cuối (s)",
    ),
    ("num_head_tilts", "số đoạn |head_pitch - trung vị phiên| >= head_tilt_deg"),
    ("num_cough_events", "số đoạn cough"),
    ("chewing_flag", "1 nếu chin_energy_after_mouth >= chewing_chin_energy_min"),
    ("spit_out_flag", "1 nếu có ít nhất một đoạn spit_out"),
    ("num_retries", "max(0, số đoạn pill_to_mouth - 1)"),
    ("mar_mean_swallow", "MAR trung bình trên khung swallow thấy mặt (0 nếu không có)"),
    ("mar_max_swallow", "MAR lớn nhất trên khung swallow thấy mặt (0 nếu không có)"),
    (
        "jaw_motion_energy",
        "độ lệch chuẩn chin_vy từ đầu pill_to_mouth đầu tới hết hoạt động (IOD/s)",
    ),
    # --- bổ sung
    ("duration_sec", "từ đầu hành động không-idle đầu tới cuối hành động không-idle cuối (s)"),
    ("num_pill_to_mouth", "số đoạn pill_to_mouth"),
    ("drink_sec_total", "tổng thời gian drink_water (s)"),
    ("chin_energy_after_mouth", "độ lệch chuẩn chin_vy từ cuối pill_to_mouth đầu tới ngụm đầu"),
    ("face_ok_rate", "tỉ lệ khung face_ok = 1"),
    ("pill_after_drink_frac", "tỉ lệ khung pill_conf > ngưỡng sau ngụm đầu (thuốc còn thấy)"),
)
SESSION_FEATURE_NAMES: tuple[str, ...] = tuple(n for n, _ in SESSION_FEATURES)
SESSION_INDEX: dict[str, int] = {n: i for i, n in enumerate(SESSION_FEATURE_NAMES)}
NUM_SESSION_FEATURES: int = len(SESSION_FEATURES)

_FACE = GROUPS.index("face")
_HAND = GROUPS.index("hand")


def runs(mask: np.ndarray, min_len: int = 1) -> list[tuple[int, int]]:
    """Các đoạn True liên tiếp [a, b) có độ dài >= ``min_len``."""
    m = np.asarray(mask, dtype=bool)
    if m.size == 0:
        return []
    d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return [(int(a), int(b)) for a, b in zip(starts, ends, strict=True) if b - a >= min_len]


def _std(x: np.ndarray) -> float:
    return float(np.std(x)) if x.size >= 2 else 0.0


def compute_session_features(
    features: np.ndarray,
    masks: np.ndarray,
    actions: np.ndarray,
    fps: float,
    cfg: AppConfig,
) -> np.ndarray:
    """Vector đặc trưng phiên (NUM_SESSION_FEATURES,) float64."""
    n = features.shape[0]
    if features.shape != (n, NUM_FEATURES) or masks.shape != (n, NUM_MASKS):
        raise ValueError("features phải (T, NUM_FEATURES), masks phải (T, NUM_MASKS)")
    if actions.shape != (n,):
        raise ValueError("actions phải có dạng (T,)")
    min_len = max(1, round(cfg.difficulty.min_run_sec * fps))
    a = np.asarray(actions, dtype=np.int64)

    def action_runs(name: str) -> list[tuple[int, int]]:
        return runs(a == ACTION_INDEX[name], min_len)

    d = cfg.difficulty
    sips = action_runs("drink_water")
    ptm = action_runs("pill_to_mouth")
    swallow = action_runs("swallow")
    active = [r for name in ACTION_INDEX if name != "idle" for r in action_runs(name)]
    act_start = min(s for s, _ in active) if active else 0
    act_end = max(b for _, b in active) if active else 0

    face = masks[:, _FACE] > 0
    chin = features[:, FEATURE_INDEX["chin_vy"]]
    pitch = features[:, FEATURE_INDEX["head_pitch"]]
    mar = features[:, FEATURE_INDEX["mar"]]
    pill = features[:, FEATURE_INDEX["pill_conf"]] > cfg.windowing.pill_conf_threshold

    def span(a: int, b: int) -> np.ndarray:
        m = np.zeros(n, dtype=bool)
        m[a:b] = True
        return m

    if ptm:
        lo = ptm[0][1]
        hi = next((s for s, _ in sips if s >= lo), n)
        chin_after = _std(chin[span(lo, hi) & face])
        jaw = _std(chin[span(ptm[0][0], max(act_end, ptm[0][1])) & face])
        in_mouth_to_end = max(0.0, (act_end - ptm[0][1]) / fps)
    else:
        chin_after, in_mouth_to_end = 0.0, 0.0
        jaw = _std(chin[face])
    # Ngả đầu: so với trung vị của chính phiên (khử độ lệch riêng từng người, không phụ thuộc
    # quy ước dấu head_pitch chưa kiểm với video thật).
    if face.any():
        dev = np.abs(pitch - np.median(pitch[face])) >= d.head_tilt_deg
        tilts = len(runs(dev & face, min_len))
    else:
        tilts = 0
    sw = np.zeros(n, dtype=bool)
    for a0, b0 in swallow:
        sw[a0:b0] = True
    mar_sw = mar[sw & face]
    after_drink = span(sips[0][0], n) if sips else np.zeros(n, dtype=bool)

    vals = {
        "num_sips": len(sips),
        "time_pill_in_mouth_to_end": in_mouth_to_end,
        "num_head_tilts": tilts,
        "num_cough_events": len(action_runs("cough")),
        "chewing_flag": float(chin_after >= d.chewing_chin_energy_min),
        "spit_out_flag": float(bool(action_runs("spit_out"))),
        "num_retries": max(0, len(ptm) - 1),
        "mar_mean_swallow": float(mar_sw.mean()) if mar_sw.size else 0.0,
        "mar_max_swallow": float(mar_sw.max()) if mar_sw.size else 0.0,
        "jaw_motion_energy": jaw,
        "duration_sec": (act_end - act_start) / fps,
        "num_pill_to_mouth": len(ptm),
        "drink_sec_total": sum(b - s for s, b in sips) / fps,
        "chin_energy_after_mouth": chin_after,
        "face_ok_rate": float(face.mean()) if n else 0.0,
        "pill_after_drink_frac": float(pill[after_drink].mean()) if after_drink.any() else 0.0,
    }
    out = np.array([vals[k] for k in SESSION_FEATURE_NAMES], dtype=np.float64)
    if not np.isfinite(out).all():  # bảo vệ; không nên xảy ra
        raise AssertionError("đặc trưng phiên có NaN/Inf")
    return out
