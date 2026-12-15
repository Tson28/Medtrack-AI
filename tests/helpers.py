"""Hàm dựng cảnh MediaPipe có số đo chính xác cho test đặc trưng."""

from __future__ import annotations

import numpy as np

from medtrack.perception.mp_extractor import (
    FaceObs,
    HandObs,
    MPResult,
    PoseObs,
    build_face_landmarks,
    build_hand_landmarks,
    build_pose_landmarks,
    rotation_matrix_yxz,
)
from medtrack.schemas import Detection

SIZE = (640, 480)
CENTER = (320.0, 200.0)  # trung điểm hai mắt
IOD = 100.0
MOUTH = (CENTER[0], CENTER[1] + 0.9 * IOD)  # tâm miệng của build_face_landmarks mặc định


def face_obs(
    size=SIZE, center=CENTER, iod=IOD, mar=0.3, pitch=0.0, yaw=0.0, chin_shift=0.0, scale=1.0
):
    lm = build_face_landmarks(size, center, iod, mar, chin_shift_px=chin_shift)
    m = np.eye(4)
    m[:3, :3] = rotation_matrix_yxz(pitch, yaw) * scale
    return FaceObs(lm, m)


def hand_obs(size=SIZE, wrist=(520.0, 290.0), palm=60.0, openness=1.5, pinch=30.0, score=0.9):
    return HandObs(build_hand_landmarks(size, wrist, palm, openness, pinch), "Right", score)


def pose_obs(points=None, vis=None, size=SIZE):
    pts = {
        0: (320.0, 300.0), 9: (300.0, MOUTH[1]), 10: (340.0, MOUTH[1]),
        11: (220.0, 400.0), 12: (420.0, 400.0),
        13: (200.0, 500.0), 14: (420.0, 500.0), 15: (200.0, 600.0), 16: (520.0, 500.0),
    }  # fmt: skip
    pts.update(points or {})
    lm, v = build_pose_landmarks(size, pts, default_px=CENTER, visibility=vis)
    return PoseObs(lm, v)


def mp_result(size=SIZE, face=None, hands=(), pose=None):
    return MPResult(image_size=size, face=face, hands=list(hands), pose=pose)


def det(cls, cx, cy, half=10.0, conf=0.9):
    return Detection(cls=cls, conf=conf, xyxy=(cx - half, cy - half, cx + half, cy + half))


def make_video(path, n_frames=90, fps=30.0, size=(320, 240)):
    """Ghi một video ngắn tổng hợp (hình tròn di chuyển); bỏ qua test nếu không ghi được."""
    import cv2
    import pytest

    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not vw.isOpened():
        pytest.skip("OpenCV không ghi được mp4 trong môi trường này")
    for i in range(n_frames):
        f = np.full((size[1], size[0], 3), 30, np.uint8)
        cv2.circle(f, (20 + 2 * i % size[0], size[1] // 2), 15, (0, 200, 255), -1)
        vw.write(f)
    vw.release()
    return path
