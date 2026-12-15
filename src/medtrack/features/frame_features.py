"""Vector đặc trưng mỗi khung hình: 27 chiều + 4 mask (xem FEATURE_SPEC.md).

Gồm các hàm thuần (MAR, khoảng cách chuẩn hóa, góc) để test số học độc lập, và lớp
``FrameFeatureExtractor`` có trạng thái lo việc ghép nối, vận tốc, mask và giữ-suy-giảm.

Quy tắc dữ liệu thiếu (đặc tả mục 3): khi một nhóm mất, giữ giá trị cũ tối đa ``hold_max_sec`` với
trọng số suy giảm tuyến tính (mask = 1), sau đó về 0 và mask = 0. Không bao giờ điền 0 mà không có
chỉ báo (mask, hoặc conf = 0 với đặc trưng vật thể).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from medtrack.config import AppConfig
from medtrack.features.missing import GroupHold
from medtrack.features.spec import (
    FEATURE_INDEX,
    GROUP_SLICES,
    GROUPS,
    MOUTH_REF_IDX,
    NUM_FEATURES,
    NUM_INPUT_DIMS,
    NUM_MASKS,
)
from medtrack.perception.mp_extractor import (
    FaceObs,
    HandObs,
    MPResult,
    PoseObs,
    euler_yxz_from_matrix,
)
from medtrack.schemas import Detection, FrameFeatures

# Chỉ số điểm mốc dùng (MediaPipe Face Mesh / Hand / Pose)
UP_LIP, LOW_LIP, MOUTH_L, MOUTH_R = 13, 14, 78, 308
EYE_L, EYE_R, CHIN = 33, 263, 152
HAND_WRIST, HAND_THUMB_TIP, HAND_INDEX_TIP, HAND_MID_MCP = 0, 4, 8, 9
HAND_TIPS = (4, 8, 12, 16, 20)
POSE_NOSE, POSE_MOUTH = 0, (9, 10)
POSE_SHOULDERS = (11, 12)
POSE_ARMS = ((11, 13, 15), (12, 14, 16))  # (vai, khuỷu, cổ tay)
_EPS = 1e-9

IMG_Size = tuple[int, int]


# --------------------------------------------------------------------------- hàm thuần


def to_px(landmarks: np.ndarray, image_size: IMG_Size) -> np.ndarray:
    """Đổi điểm mốc chuẩn hóa (N, >=2) sang pixel (N, 2)."""
    w, h = image_size
    return np.asarray(landmarks, dtype=np.float64)[:, :2] * np.array([w, h], dtype=np.float64)


def mouth_center(face_px: np.ndarray) -> np.ndarray:
    """Tâm miệng = trung bình các điểm mốc 13, 14, 78, 308 (pixel)."""
    return face_px[[UP_LIP, LOW_LIP, MOUTH_L, MOUTH_R]].mean(axis=0)


def inter_eye_distance(face_px: np.ndarray) -> float:
    """IOD = |p33 − p263| (pixel)."""
    return float(np.linalg.norm(face_px[EYE_L] - face_px[EYE_R]))


def compute_mar(face_px: np.ndarray, min_width_px: float = 1e-6) -> float | None:
    """MAR = |y13 − y14| / |x78 − x308|; ``None`` nếu bề rộng miệng nhỏ hơn ``min_width_px``."""
    width = abs(face_px[MOUTH_L, 0] - face_px[MOUTH_R, 0])
    if width < min_width_px:
        return None
    return float(abs(face_px[UP_LIP, 1] - face_px[LOW_LIP, 1]) / width)


def normalized_distance(point_px: np.ndarray, ref_px: np.ndarray, iod_px: float) -> float:
    """Khoảng cách Euclid giữa hai điểm, chia cho IOD."""
    return float(np.linalg.norm(np.asarray(point_px) - np.asarray(ref_px)) / iod_px)


def hand_openness(hand_px: np.ndarray) -> float | None:
    """Độ mở bàn tay = TB |p_i − p0| (i ∈ 4, 8, 12, 16, 20) / |p9 − p0|; None nếu suy biến."""
    palm = float(np.linalg.norm(hand_px[HAND_MID_MCP] - hand_px[HAND_WRIST]))
    if palm < _EPS:
        return None
    tips = np.linalg.norm(hand_px[list(HAND_TIPS)] - hand_px[HAND_WRIST], axis=1)
    return float(tips.mean() / palm)


def angle_at(vertex: np.ndarray, a: np.ndarray, b: np.ndarray) -> float | None:
    """Góc (độ, 0-180) tại ``vertex`` giữa các tia tới ``a`` và ``b``; None nếu một tia dài 0."""
    va, vb = np.asarray(a) - vertex, np.asarray(b) - vertex
    na, nb = np.linalg.norm(va), np.linalg.norm(vb)
    if na < _EPS or nb < _EPS:
        return None
    cos = float(np.clip(np.dot(va, vb) / (na * nb), -1.0, 1.0))
    return math.degrees(math.acos(cos))


def head_tilt_deg(nose_px: np.ndarray, shoulders_px: np.ndarray) -> float:
    """Góc giữa vectơ (trung điểm vai → mũi) và phương thẳng đứng lên; dương = mũi lệch phải."""
    vec = np.asarray(nose_px) - np.asarray(shoulders_px).mean(axis=0)
    return math.degrees(math.atan2(vec[0], -vec[1]))


# --------------------------------------------------------------------------- kết quả


@dataclass(frozen=True)
class FrameResult:
    """Kết quả của một khung.

    Attributes:
        values: (NUM_FEATURES,) float32, đã áp giữ-suy-giảm.
        mask: (NUM_MASKS,) uint8; mask = 0 thì mọi đặc trưng của nhóm bằng 0.
        raw_ok: (NUM_MASKS,) bool; nhóm có được quan sát TRONG khung này (trước giữ-suy-giảm).
    """

    values: np.ndarray
    mask: np.ndarray
    raw_ok: np.ndarray

    def to_model_vector(self) -> np.ndarray:
        """Vector đầu vào mô hình (NUM_INPUT_DIMS,): đặc trưng rồi mask."""
        return np.concatenate([self.values, self.mask.astype(np.float32)]).astype(np.float32)

    def to_schema(self, frame_idx: int, timestamp_sec: float) -> FrameFeatures:
        """Chuyển sang ``FrameFeatures`` (kiểm tra bất biến bằng pydantic)."""
        return FrameFeatures(
            frame_idx=frame_idx,
            timestamp_sec=timestamp_sec,
            values=[float(v) for v in self.values],
            mask=[int(m) for m in self.mask],
        )


@dataclass(frozen=True)
class _Ref:
    mouth: np.ndarray
    iod: float


# --------------------------------------------------------------------------- trích xuất


class FrameFeatureExtractor:
    """Tính đặc trưng khung từ kết quả YOLO và MediaPipe, có trạng thái theo clip.

    Args:
        cfg: cấu hình ứng dụng.
        fps: FPS lấy mẫu thực tế (mặc định ``cfg.video.fps``); dùng cho vận tốc và số khung giữ.
    """

    def __init__(self, cfg: AppConfig, fps: float | None = None) -> None:
        self.cfg = cfg
        self.fps = float(fps if fps is not None else cfg.video.fps)
        self.hold_frames = round(cfg.features.hold_max_sec * self.fps)
        self._holds = {
            g: GroupHold(GROUP_SLICES[g].stop - GROUP_SLICES[g].start, self.hold_frames)
            for g in GROUPS
        }
        self._yolo_groups = {k: {c.value for c in v} for k, v in cfg.yolo.groups.items()}
        self.reset()

    def reset(self) -> None:
        """Xóa trạng thái (bắt đầu clip mới)."""
        for h in self._holds.values():
            h.reset()
        self._ref: _Ref | None = None
        self._ref_age = 0
        self._prev_chin_y: float | None = None
        self._prev_wrists: list[np.ndarray] = []

    # -- nhóm face --------------------------------------------------------
    def _face(self, face: FaceObs, size: IMG_Size) -> tuple[np.ndarray, _Ref] | None:
        f = self.cfg.features
        px = to_px(face.landmarks, size)
        iod = inter_eye_distance(px)
        mar = compute_mar(px, f.min_mouth_width_px)
        if iod < f.min_iod_px or mar is None or face.transform is None:
            return None
        try:
            pitch, yaw, _ = euler_yxz_from_matrix(face.transform)
        except ValueError:
            return None
        chin_y = float(px[CHIN, 1])
        vy = 0.0 if self._prev_chin_y is None else (chin_y - self._prev_chin_y) * self.fps / iod
        self._prev_chin_y = chin_y
        vec = np.array(
            [mar, pitch * f.head_pose_sign.pitch, yaw * f.head_pose_sign.yaw, vy, iod / size[1]]
        )
        return vec, _Ref(mouth_center(px), iod)

    # -- nhóm hand --------------------------------------------------------
    def _hand(
        self, hands: Sequence[HandObs], size: IMG_Size, ref: _Ref | None
    ) -> np.ndarray | None:
        valid = []
        for h in hands:
            px = to_px(h.landmarks, size)
            if hand_openness(px) is not None:
                valid.append((h, px))
        if not valid:
            return None
        if ref is not None:
            k = min(
                range(len(valid)), key=lambda i: np.linalg.norm(valid[i][1][HAND_WRIST] - ref.mouth)
            )
        else:
            k = max(range(len(valid)), key=lambda i: valid[i][0].score)
        px = valid[k][1]
        openness = hand_openness(px)
        out = np.zeros(6)
        if ref is not None:
            out[0] = normalized_distance(px[HAND_INDEX_TIP], ref.mouth, ref.iod)
            out[1] = normalized_distance(px[HAND_THUMB_TIP], ref.mouth, ref.iod)
            out[2] = normalized_distance(px[HAND_WRIST], ref.mouth, ref.iod)
            if self._prev_wrists:
                d = min(float(np.linalg.norm(px[HAND_WRIST] - p)) for p in self._prev_wrists)
                out[3] = d * self.fps / ref.iod
            out[4] = normalized_distance(px[HAND_THUMB_TIP], px[HAND_INDEX_TIP], ref.iod)
        out[5] = openness if openness is not None else 0.0
        return out

    # -- nhóm pose --------------------------------------------------------
    def _pose(self, pose: PoseObs, size: IMG_Size, ref: _Ref | None) -> np.ndarray | None:
        thr = self.cfg.features.pose_min_visibility
        vis = pose.visibility
        if vis[POSE_NOSE] < thr or any(vis[i] < thr for i in POSE_SHOULDERS):
            return None
        px = to_px(pose.landmarks, size)
        mouth_ok = all(vis[i] >= thr for i in POSE_MOUTH)
        mouth_proxy = px[list(POSE_MOUTH)].mean(axis=0) if mouth_ok else px[POSE_NOSE]
        best: tuple[float, float, np.ndarray] | None = None
        for s, e, w in POSE_ARMS:
            if min(vis[s], vis[e], vis[w]) < thr:
                continue
            elbow = angle_at(px[e], px[s], px[w])
            if elbow is None:
                continue
            dist = float(np.linalg.norm(px[w] - mouth_proxy))
            if best is None or dist < best[0]:
                best = (dist, elbow, px[w])
        if best is None:
            return None
        _, elbow, wrist = best
        out = np.zeros(4)
        out[0] = head_tilt_deg(px[POSE_NOSE], px[list(POSE_SHOULDERS)])
        out[1] = elbow
        if ref is not None:
            out[2] = (wrist[0] - ref.mouth[0]) / ref.iod
            out[3] = (wrist[1] - ref.mouth[1]) / ref.iod
        return out

    # -- nhóm yolo --------------------------------------------------------
    def _yolo(self, dets: Sequence[Detection], ref: _Ref | None) -> np.ndarray:
        out = np.zeros(12)
        for j, group in enumerate(("pill", "cup", "container")):
            classes = self._yolo_groups[group]
            cands = [d for d in dets if d.cls.value in classes and d.conf > 0.0]
            if not cands:
                continue
            best = max(cands, key=lambda d: d.conf)
            out[4 * j] = best.conf
            if ref is not None:
                c = np.asarray(best.center)
                dx, dy = (c[0] - ref.mouth[0]) / ref.iod, (c[1] - ref.mouth[1]) / ref.iod
                out[4 * j + 1 : 4 * j + 4] = (dx, dy, math.hypot(dx, dy))
        return out

    # -- cập nhật ---------------------------------------------------------
    def update(self, yolo: Sequence[Detection] | None, mp: MPResult | None) -> FrameResult:
        """Xử lý một khung.

        Args:
            yolo: danh sách phát hiện; ``None`` nếu YOLO không chạy được (yolo_ok = 0).
            mp: kết quả MediaPipe; ``None`` nếu không chạy (face/hand/pose đều không quan sát được).
        """
        size = mp.image_size if mp is not None else None

        face_vec = None
        face_ref: _Ref | None = None
        if mp is not None and mp.face is not None and size is not None:
            res = self._face(mp.face, size)
            if res is not None:
                face_vec, face_ref = res
        if face_vec is None:
            self._prev_chin_y = None
            self._ref_age += 1
        else:
            self._ref, self._ref_age = face_ref, 0
        if face_ref is not None:
            ref: _Ref | None = face_ref
        elif self._ref is not None and self._ref_age < self.hold_frames:
            ref = self._ref  # tham chiếu mặt được giữ (không suy giảm)
        else:
            ref = None

        hand_vec = None
        if mp is not None and size is not None and mp.hands:
            hand_vec = self._hand(mp.hands, size, ref)
        self._prev_wrists = (
            [to_px(h.landmarks, size)[HAND_WRIST] for h in mp.hands]
            if mp is not None and size is not None and mp.hands
            else []
        )
        pose_vec = (
            self._pose(mp.pose, size, ref)
            if mp is not None and size is not None and mp.pose
            else None
        )
        yolo_vec = self._yolo(yolo, ref) if yolo is not None else None

        raw = {"yolo": yolo_vec, "face": face_vec, "hand": hand_vec, "pose": pose_vec}
        values = np.zeros(NUM_FEATURES)
        mask = np.zeros(NUM_MASKS, dtype=np.uint8)
        raw_ok = np.zeros(NUM_MASKS, dtype=bool)
        for gi, g in enumerate(GROUPS):
            v, m = self._holds[g].update(raw[g])
            values[GROUP_SLICES[g]] = v
            mask[gi] = m
            raw_ok[gi] = raw[g] is not None
        if ref is None:
            values[MOUTH_REF_IDX] = 0.0  # hết tham chiếu mặt: đặc trưng phụ thuộc về 0
        return FrameResult(values.astype(np.float32), mask, raw_ok)


__all__ = [
    "FEATURE_INDEX",
    "NUM_INPUT_DIMS",
    "FrameFeatureExtractor",
    "FrameResult",
    "angle_at",
    "compute_mar",
    "hand_openness",
    "head_tilt_deg",
    "inter_eye_distance",
    "mouth_center",
    "normalized_distance",
    "to_px",
]
