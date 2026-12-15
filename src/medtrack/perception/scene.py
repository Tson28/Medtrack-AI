"""Kịch bản giả lập một lần uống thuốc, lặp theo chu kỳ, dùng chung cho detector/MediaPipe giả.

Chỉ để kiểm thử đường ống: nội dung ảnh KHÔNG được dùng. Trạng thái là hàm tất định của thời gian
(và seed), nên YOLO giả và MediaPipe giả luôn nhất quán với nhau.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from medtrack.config import MockConfig

GROUPS = ("yolo", "face", "hand", "pose")


@dataclass(frozen=True)
class SceneState:
    """Trạng thái cảnh tại một thời điểm."""

    t: float
    action: str  # nhãn hành động gần đúng (để test); không phải nhãn thật
    yolo_available: bool
    face_visible: bool
    hand_visible: bool
    pose_visible: bool
    mouth_open: float  # MAR mục tiêu
    pitch_deg: float
    yaw_deg: float
    hand_near: float  # 0 = tay xa miệng, 1 = tay ở miệng
    pill_visible: bool
    pill_near: float
    cup_visible: bool
    cup_near: float
    container_visible: bool
    chin_osc: float  # dịch cằm theo trục dọc, đơn vị IOD


# (cuối pha theo tỉ lệ chu kỳ, tên pha)
_PHASES: tuple[tuple[float, str], ...] = (
    (0.12, "idle"),
    (0.28, "pick_pill"),
    (0.38, "pill_to_mouth"),
    (0.44, "idle_after"),
    (0.64, "drink_water"),
    (0.74, "swallow"),
    (0.88, "open_mouth_check"),
    (1.00, "idle"),
)


class DemoScene:
    """Cảnh uống thuốc lặp lại + các khoảng mất quan sát ngẫu nhiên (theo seed)."""

    def __init__(self, cfg: MockConfig) -> None:
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)
        self._dropouts: dict[str, list[tuple[float, float]]] = {}
        for g in GROUPS:
            rate = cfg.dropout_rate_per_min.get(g, 0.0)
            k = int(rng.poisson(rate * cfg.dropout_horizon_sec / 60.0))
            starts = rng.uniform(0.0, cfg.dropout_horizon_sec, size=k)
            lens = rng.uniform(*cfg.dropout_length_sec, size=k)
            self._dropouts[g] = [
                (float(s), float(s + n)) for s, n in zip(starts, lens, strict=True)
            ]

    def _dropped(self, group: str, t: float) -> bool:
        return any(a <= t < b for a, b in self._dropouts[group])

    def state(self, t: float) -> SceneState:
        """Trạng thái cảnh tại thời điểm ``t`` (giây)."""
        period = self.cfg.scene_period_sec
        frac = (t % period) / period
        start = 0.0
        phase, u = "idle", 0.0
        for end, name in _PHASES:
            if frac < end:
                phase, u = name, (frac - start) / (end - start)
                break
            start = end

        hand_visible, hand_near = False, 0.0
        pill_visible, pill_near = False, 0.0
        cup_visible, cup_near = True, 0.0
        mouth, pitch, chin = 0.05, 0.0, 0.0
        if phase == "pick_pill":
            hand_visible, hand_near = True, 0.1 + 0.3 * u
            pill_visible = True
        elif phase == "pill_to_mouth":
            hand_visible, hand_near = True, 0.4 + 0.6 * u
            pill_visible, pill_near = True, u
            mouth = 0.05 + 0.30 * u
        elif phase == "idle_after":
            hand_visible, hand_near = True, 0.8 - 0.6 * u
            mouth = 0.15
        elif phase == "drink_water":
            ramp = min(1.0, 3.0 * u)
            hand_visible, hand_near = True, 0.9
            cup_near, pitch, mouth = ramp, -20.0 * ramp, 0.20
        elif phase == "swallow":
            hand_visible, hand_near = True, 0.5
            cup_near, pitch, mouth = 0.3, -8.0, 0.08
            chin = 0.12 * math.sin(2 * math.pi * 2.0 * t)
        elif phase == "open_mouth_check":
            mouth, pitch = 0.65, -5.0
        action = "idle" if phase == "idle_after" else phase
        return SceneState(
            t=t,
            action=action,
            yolo_available=not self._dropped("yolo", t),
            face_visible=not self._dropped("face", t),
            hand_visible=hand_visible and not self._dropped("hand", t),
            pose_visible=not self._dropped("pose", t),
            mouth_open=mouth,
            pitch_deg=pitch,
            yaw_deg=3.0 * math.sin(2 * math.pi * t / 5.0),
            hand_near=hand_near,
            pill_visible=pill_visible,
            pill_near=pill_near,
            cup_visible=cup_visible,
            cup_near=cup_near,
            container_visible=True,
            chin_osc=chin,
        )
