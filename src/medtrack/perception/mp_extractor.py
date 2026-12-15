"""MediaPipe Tasks: Face (478 điểm), Hands (tối đa 2), Pose (33 điểm) + bản giả lập.

Kết quả là ``MPResult`` có cờ quan sát được/không cho từng nhóm. Điểm mốc ở dạng CHUẨN HÓA
(0-1 theo rộng/cao ảnh) đúng như MediaPipe trả về; ``frame_features`` đổi sang pixel.

API đã được đối chiếu bằng cách chạy ``dataclasses.fields`` trên mediapipe 1.2.3:
``FaceLandmarkerOptions(running_mode, num_faces, min_face_detection_confidence,
min_face_presence_confidence, min_tracking_confidence, output_facial_transformation_matrixes)``;
``HandLandmarkerOptions(num_hands, min_hand_*...)``; ``PoseLandmarkerOptions(num_poses, ...)``;
``detect_for_video(image, timestamp_ms)``. CHƯA chạy với tệp ``.task`` thật (môi trường phát triển
không tải được): xem docs/ASSUMPTIONS.md.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from medtrack.config import MediaPipeConfig, MockConfig
from medtrack.perception.scene import DemoScene, SceneState

log = logging.getLogger(__name__)

N_FACE, N_HAND, N_POSE = 478, 21, 33


# --------------------------------------------------------------------------- cấu trúc kết quả


@dataclass
class FaceObs:
    """Một khuôn mặt: điểm mốc (478, 3) chuẩn hóa và ma trận biến đổi khuôn mặt 4x4."""

    landmarks: np.ndarray
    transform: np.ndarray | None = None


@dataclass
class HandObs:
    """Một bàn tay: điểm mốc (21, 3) chuẩn hóa, nhãn trái/phải và điểm tin cậy."""

    landmarks: np.ndarray
    handedness: str | None = None
    score: float = 1.0


@dataclass
class PoseObs:
    """Một tư thế: điểm mốc (33, 3) chuẩn hóa và độ hiển thị (33,)."""

    landmarks: np.ndarray
    visibility: np.ndarray


@dataclass
class MPResult:
    """Kết quả MediaPipe cho một khung; ``image_size`` = (rộng, cao) pixel."""

    image_size: tuple[int, int]
    face: FaceObs | None = None
    hands: list[HandObs] = field(default_factory=list)
    pose: PoseObs | None = None

    @property
    def face_ok(self) -> bool:
        """Có thấy mặt."""
        return self.face is not None

    @property
    def hand_ok(self) -> bool:
        """Có thấy ít nhất một bàn tay."""
        return len(self.hands) > 0

    @property
    def pose_ok(self) -> bool:
        """Có thấy tư thế."""
        return self.pose is not None


class MPExtractor(Protocol):
    """Giao diện bộ trích xuất MediaPipe."""

    name: str
    last_timings: dict[str, float]

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> MPResult:
        """Xử lý một khung."""
        ...

    def close(self) -> None:
        """Giải phóng tài nguyên."""
        ...


# --------------------------------------------------------------------------- góc đầu


def rotation_matrix_yxz(pitch_deg: float, yaw_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    """R = Ry(yaw) · Rx(pitch) · Rz(roll) (ma trận 3x3)."""
    p, y, r = (math.radians(a) for a in (pitch_deg, yaw_deg, roll_deg))
    rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    return ry @ rx @ rz


def euler_yxz_from_matrix(matrix: np.ndarray) -> tuple[float, float, float]:
    """Phân rã Euler YXZ -> (pitch, yaw, roll) độ từ ma trận 3x3 hoặc 4x4 (bỏ tỉ lệ, tịnh tiến)."""
    rot = np.asarray(matrix, dtype=np.float64)[:3, :3]
    norms = np.linalg.norm(rot, axis=0)
    if not np.all(norms > 1e-9):
        raise ValueError("Ma trận quay suy biến")
    rot = rot / norms
    pitch = math.asin(float(np.clip(-rot[1, 2], -1.0, 1.0)))
    yaw = math.atan2(rot[0, 2], rot[2, 2])
    roll = math.atan2(rot[1, 0], rot[1, 1])
    return math.degrees(pitch), math.degrees(yaw), math.degrees(roll)


# --------------------------------------------------------------------------- MediaPipe thật


class ModelFileMissingError(FileNotFoundError):
    """Thiếu tệp mô hình .task."""


def _to_mp_image(frame_bgr: np.ndarray) -> Any:
    import cv2
    import mediapipe as mp

    rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


def _lm_array(landmarks: Any) -> np.ndarray:
    return np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float64)


class MediaPipeExtractor:
    """Face/Hand/Pose Landmarker ở chế độ VIDEO (dấu thời gian tăng nghiêm ngặt).

    Args:
        cfg: cấu hình MediaPipe (đường dẫn mô hình, ngưỡng).
        landmarkers: bộ ba (face, hand, pose) đã tạo sẵn, để tiêm khi test; mặc định tạo từ
            tệp ``.task`` trong ``cfg``.
    """

    name = "mediapipe"

    def __init__(
        self, cfg: MediaPipeConfig, landmarkers: tuple[Any, Any, Any] | None = None
    ) -> None:
        self.cfg = cfg
        self.last_timings: dict[str, float] = {}
        self._last_ts = -1
        self._warned_no_matrix = False
        if landmarkers is None:
            landmarkers = self._create(cfg)
        self._face, self._hand, self._pose = landmarkers

    @staticmethod
    def _create(cfg: MediaPipeConfig) -> tuple[Any, Any, Any]:
        for label, p in (
            ("face", cfg.face_model_path),
            ("hand", cfg.hand_model_path),
            ("pose", cfg.pose_model_path),
        ):
            if not Path(p).is_file():
                raise ModelFileMissingError(
                    f"Thiếu mô hình MediaPipe {label}: {p}. Tải tệp .task từ tài liệu MediaPipe "
                    "Tasks rồi đặt đúng đường dẫn trong configs/default.yaml (mediapipe.*), "
                    "hoặc dùng --mock."
                )
        try:
            from mediapipe.tasks.python import BaseOptions, vision
        except ImportError as exc:  # pragma: no cover - phụ thuộc môi trường
            raise RuntimeError("Chưa cài mediapipe. Chạy: pip install -e '.[vision]'") from exc
        video = vision.RunningMode.VIDEO
        face = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=cfg.face_model_path),
                running_mode=video,
                num_faces=1,
                min_face_detection_confidence=cfg.min_detection_conf,
                min_face_presence_confidence=cfg.min_presence_conf,
                min_tracking_confidence=cfg.min_tracking_conf,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=True,
            )
        )
        hand = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=cfg.hand_model_path),
                running_mode=video,
                num_hands=cfg.num_hands,
                min_hand_detection_confidence=cfg.min_detection_conf,
                min_hand_presence_confidence=cfg.min_presence_conf,
                min_tracking_confidence=cfg.min_tracking_conf,
            )
        )
        pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=cfg.pose_model_path),
                running_mode=video,
                num_poses=1,
                min_pose_detection_confidence=cfg.min_detection_conf,
                min_pose_presence_confidence=cfg.min_presence_conf,
                min_tracking_confidence=cfg.min_tracking_conf,
            )
        )
        return face, hand, pose

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> MPResult:
        """Chạy cả ba landmarker trên một khung và đo độ trễ từng khối (``last_timings``)."""
        h, w = frame_bgr.shape[:2]
        ts = max(int(timestamp_ms), self._last_ts + 1)  # VIDEO mode đòi dấu thời gian tăng
        self._last_ts = ts
        image = _to_mp_image(frame_bgr)
        result = MPResult(image_size=(w, h))

        t0 = time.perf_counter()
        fres = self._face.detect_for_video(image, ts)
        self.last_timings["mp_face"] = (time.perf_counter() - t0) * 1000.0
        if fres.face_landmarks:
            mats = fres.facial_transformation_matrixes
            if mats:
                result.face = FaceObs(_lm_array(fres.face_landmarks[0]), np.asarray(mats[0]))
            elif not self._warned_no_matrix:
                log.warning("FaceLandmarker không trả ma trận biến đổi; coi như không thấy mặt")
                self._warned_no_matrix = True

        t0 = time.perf_counter()
        hres = self._hand.detect_for_video(image, ts)
        self.last_timings["mp_hand"] = (time.perf_counter() - t0) * 1000.0
        for i, lms in enumerate(hres.hand_landmarks or []):
            cat = hres.handedness[i][0] if hres.handedness and hres.handedness[i] else None
            result.hands.append(
                HandObs(
                    _lm_array(lms),
                    cat.category_name if cat is not None else None,
                    float(cat.score) if cat is not None and cat.score is not None else 1.0,
                )
            )

        t0 = time.perf_counter()
        pres = self._pose.detect_for_video(image, ts)
        self.last_timings["mp_pose"] = (time.perf_counter() - t0) * 1000.0
        if pres.pose_landmarks:
            lms = pres.pose_landmarks[0]
            vis = np.array([1.0 if lm.visibility is None else lm.visibility for lm in lms])
            result.pose = PoseObs(_lm_array(lms), vis)
        return result

    def close(self) -> None:
        """Đóng ba landmarker."""
        for lm in (self._face, self._hand, self._pose):
            lm.close()


# --------------------------------------------------------------------------- dựng điểm mốc


def build_face_landmarks(
    image_size: tuple[int, int],
    center_px: tuple[float, float],
    iod_px: float,
    mar: float,
    mouth_width_iod: float = 0.75,
    mouth_dy_iod: float = 0.9,
    chin_dy_iod: float = 0.8,
    chin_shift_px: float = 0.0,
) -> np.ndarray:
    """Dựng 478 điểm mốc mặt có các điểm khóa ĐÚNG số đo yêu cầu.

    ``center_px`` là trung điểm hai mắt. Khi đó: |p33 − p263| = iod_px; MAR = |y13 − y14| /
    |x78 − x308| = mar; tâm miệng (trung bình 13, 14, 78, 308) = (cx, cy + mouth_dy_iod · iod).
    Trả về tọa độ chuẩn hóa (x/rộng, y/cao, z=0).
    """
    w, h = image_size
    cx, cy = center_px
    my = cy + mouth_dy_iod * iod_px
    mw = mouth_width_iod * iod_px
    pts = np.tile(np.array([cx, cy, 0.0]), (N_FACE, 1))
    pts[33] = (cx - iod_px / 2, cy, 0.0)
    pts[263] = (cx + iod_px / 2, cy, 0.0)
    pts[78] = (cx - mw / 2, my, 0.0)
    pts[308] = (cx + mw / 2, my, 0.0)
    pts[13] = (cx, my - mar * mw / 2, 0.0)
    pts[14] = (cx, my + mar * mw / 2, 0.0)
    pts[152] = (cx, my + chin_dy_iod * iod_px + chin_shift_px, 0.0)
    pts[:, 0] /= w
    pts[:, 1] /= h
    return pts


def build_hand_landmarks(
    image_size: tuple[int, int],
    wrist_px: tuple[float, float],
    palm_len_px: float,
    openness: float,
    pinch_px: float,
) -> np.ndarray:
    """Dựng 21 điểm mốc bàn tay có số đo ĐÚNG yêu cầu (bàn tay hướng lên trên ảnh).

    |p9 − p0| = palm_len_px; năm đầu ngón (4, 8, 12, 16, 20) cùng cách cổ tay
    ``openness · palm_len_px`` nên độ mở bàn tay = ``openness``; |p4 − p8| = pinch_px.

    Raises:
        ValueError: nếu pinch_px > 2 · bán kính đầu ngón (không dựng được hình học).
    """
    w, h = image_size
    wx, wy = wrist_px
    r = openness * palm_len_px
    if pinch_px > 2 * r:
        raise ValueError("pinch_px phải <= 2 * openness * palm_len_px")

    def at(angle: float, radius: float) -> tuple[float, float, float]:
        return (wx + radius * math.sin(angle), wy - radius * math.cos(angle), 0.0)

    a8 = -0.1
    a4 = a8 - 2 * math.asin(pinch_px / (2 * r)) if r > 0 else a8
    pts = np.tile(np.array([wx, wy, 0.0]), (N_HAND, 1))
    pts[9] = (wx, wy - palm_len_px, 0.0)
    for idx, ang in ((8, a8), (4, a4), (12, 0.0), (16, 0.25), (20, 0.5)):
        pts[idx] = at(ang, r)
    for base, tip in ((5, 8), (13, 16), (17, 20), (1, 4)):  # điểm trung gian: nội suy
        pts[base] = pts[0] + 0.5 * (pts[tip] - pts[0])
    pts[:, 0] /= w
    pts[:, 1] /= h
    return pts


def build_pose_landmarks(
    image_size: tuple[int, int],
    points_px: dict[int, tuple[float, float]],
    default_px: tuple[float, float],
    visibility: dict[int, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Dựng 33 điểm Pose: các chỉ số trong ``points_px`` đặt đúng chỗ, còn lại ở ``default_px``."""
    w, h = image_size
    pts = np.tile(np.array([default_px[0], default_px[1], 0.0]), (N_POSE, 1))
    for i, (x, y) in points_px.items():
        pts[i] = (x, y, 0.0)
    pts[:, 0] /= w
    pts[:, 1] /= h
    vis = np.ones(N_POSE)
    for i, v in (visibility or {}).items():
        vis[i] = v
    return pts, vis


# --------------------------------------------------------------------------- MediaPipe giả


class MockMediaPipe:
    """MediaPipe giả lập theo ``DemoScene``: dựng điểm mốc có hình học đúng theo cảnh.

    Không đọc nội dung ảnh (chỉ dùng kích thước khung và dấu thời gian).
    """

    name = "mock-mediapipe"

    def __init__(self, cfg: MockConfig, scene: DemoScene | None = None) -> None:
        self.cfg = cfg
        self.scene = scene or DemoScene(cfg)
        self.last_timings: dict[str, float] = {}

    def close(self) -> None:
        """Không có tài nguyên để giải phóng."""

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> MPResult:
        """Dựng kết quả giả lập tại thời điểm ``timestamp_ms``."""
        h, w = frame_bgr.shape[:2]
        st = self.scene.state(timestamp_ms / 1000.0)
        res = MPResult(image_size=(w, h))
        g = self.cfg.geometry
        iod = g.iod_rel_height * h
        cx, cy = g.face_center[0] * w, g.face_center[1] * h
        mouth = np.array([cx, cy + g.mouth_dy_iod * iod])

        if st.face_visible:
            lm = build_face_landmarks(
                (w, h),
                (cx, cy),
                iod,
                st.mouth_open,
                g.mouth_width_iod,
                g.mouth_dy_iod,
                g.chin_dy_iod,
                chin_shift_px=st.chin_osc * iod,
            )
            mat = np.eye(4)
            mat[:3, :3] = rotation_matrix_yxz(st.pitch_deg, st.yaw_deg)
            res.face = FaceObs(lm, mat)

        wrist = self._wrist_px(st, mouth, iod)
        if st.hand_visible:
            lm = build_hand_landmarks(
                (w, h),
                (float(wrist[0]), float(wrist[1])),
                0.6 * iod,
                openness=1.6,
                pinch_px=0.4 * iod,
            )
            res.hands.append(HandObs(lm, "Right", 0.95))

        if st.pose_visible:
            shoulder_y = cy + (g.mouth_dy_iod + g.chin_dy_iod + 1.2) * iod
            rest_elbow = np.array([cx + 1.6 * iod, shoulder_y + 1.4 * iod])
            raised_elbow = np.array([cx + 1.9 * iod, shoulder_y + 0.9 * iod])
            elbow = (1 - st.hand_near) * rest_elbow + st.hand_near * raised_elbow
            pts = {
                0: (cx, cy + 0.35 * iod),
                9: (mouth[0] - 0.2 * iod, mouth[1]),
                10: (mouth[0] + 0.2 * iod, mouth[1]),
                11: (cx - 1.5 * iod, shoulder_y),
                12: (cx + 1.5 * iod, shoulder_y),
                13: (cx - 1.6 * iod, shoulder_y + 1.4 * iod),
                14: (float(elbow[0]), float(elbow[1])),
                15: (cx - 1.6 * iod, shoulder_y + 2.6 * iod),
                16: (float(wrist[0]), float(wrist[1])),
            }
            lm, vis = build_pose_landmarks((w, h), pts, default_px=(cx, cy))
            res.pose = PoseObs(lm, vis)
        return res

    @staticmethod
    def _wrist_px(st: SceneState, mouth: np.ndarray, iod: float) -> np.ndarray:
        far = np.array([1.8, 2.4])
        near = np.array([0.3, 0.9])
        return mouth + ((1 - st.hand_near) * far + st.hand_near * near) * iod
