"""Bộ phát hiện vật thể: ``YoloDetector`` (bọc Ultralytics) và ``MockYoloDetector``.

Giao diện chung ``Detector``: ``detect(frame, timestamp_sec)`` trả về danh sách ``Detection`` đã
chuẩn hóa (lớp, conf trong [0, 1], hộp xyxy pixel đã cắt vào khung), hoặc ``None`` nếu bộ phát
hiện không chạy được trên khung (khi đó ``yolo_ok = 0``). Rỗng ``[]`` nghĩa là chạy được nhưng
không thấy vật nào.

API Ultralytics đã được đối chiếu với mã nguồn ultralytics 8.4.224 (``Results.boxes.xyxy/conf/cls``,
``Results.names``, tham số ``predict``).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from typing import Any, Protocol

import numpy as np

from medtrack.config import MockConfig, TilingConfig, YoloConfig
from medtrack.perception.scene import DemoScene
from medtrack.schemas import Detection, YoloClass

log = logging.getLogger(__name__)


class Detector(Protocol):
    """Giao diện bộ phát hiện."""

    name: str
    last_latency_ms: float

    def detect(
        self, frame_bgr: np.ndarray, timestamp_sec: float | None = None
    ) -> list[Detection] | None:
        """Phát hiện trên một khung."""
        ...

    def detect_batch(
        self, frames: Sequence[np.ndarray], timestamps: Sequence[float] | None = None
    ) -> list[list[Detection] | None]:
        """Phát hiện trên nhiều khung."""
        ...


# --------------------------------------------------------------------------- tiện ích


def _to_numpy(x: Any) -> np.ndarray:
    """Chuyển tensor torch hoặc mảng về numpy."""
    if hasattr(x, "cpu"):
        x = x.cpu()
    if hasattr(x, "numpy"):
        x = x.numpy()
    return np.asarray(x)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    """NMS thuần numpy; trả về chỉ số giữ lại theo thứ tự điểm giảm dần."""
    if len(boxes) == 0:
        return []
    order = np.argsort(-scores, kind="stable")
    keep: list[int] = []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    while order.size:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        if rest.size == 0:
            break
        w = np.maximum(0.0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]))
        h = np.maximum(0.0, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]))
        inter = w * h
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)
        order = rest[iou <= iou_thr]
    return keep


def tile_origins(height: int, width: int, size: int, overlap: float) -> list[tuple[int, int]]:
    """Góc trên-trái (x0, y0) của các ô phủ kín ảnh, chồng lấn ``overlap``; ô sát mép dịch vào."""
    step = max(1, int(size * (1.0 - overlap)))

    def axis(n: int) -> list[int]:
        if n <= size:
            return [0]
        pts = list(range(0, n - size, step))
        pts.append(n - size)
        return pts

    return [(x0, y0) for y0 in axis(height) for x0 in axis(width)]


def _clip_box(xyxy: Sequence[float], width: int, height: int) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    x1, x2 = sorted((min(max(x1, 0.0), width), min(max(x2, 0.0), width)))
    y1, y2 = sorted((min(max(y1, 0.0), height), min(max(y2, 0.0), height)))
    return x1, y1, x2, y2


# --------------------------------------------------------------------------- YOLO thật


class YoloDetector:
    """Bọc Ultralytics YOLO với các tham số lấy từ ``YoloConfig`` (không hard-code).

    Args:
        cfg: cấu hình YOLO.
        model: đối tượng giống ``ultralytics.YOLO`` (để tiêm khi test); mặc định nạp từ
            ``cfg.weights`` (cần cài ``ultralytics``).
    """

    name = "yolo"

    def __init__(self, cfg: YoloConfig, model: Any | None = None) -> None:
        self.cfg = cfg
        self.last_latency_ms = 0.0
        self.last_latency_per_frame_ms = 0.0
        if model is None:
            try:
                from ultralytics import YOLO
            except ImportError as exc:  # pragma: no cover - phụ thuộc môi trường
                raise RuntimeError(
                    "Chưa cài ultralytics. Chạy: pip install -e '.[vision]' (hoặc dùng --mock)"
                ) from exc
            model = YOLO(cfg.weights)
        self._model = model
        self._allowed = {c.value for c in cfg.classes}
        names = getattr(model, "names", None)
        if names:
            known = {str(n) for n in dict(names).values()}
            unknown_classes = self._allowed - known
            if not (known & self._allowed):
                raise ValueError(
                    f"Trọng số {cfg.weights!r} không có lớp nào của dự án {sorted(self._allowed)}; "
                    "cần fine-tune (train/train_yolo.py)"
                )
            if unknown_classes:
                log.warning(
                    "Trọng số %r thiếu các lớp: %s (các đặc trưng liên quan sẽ luôn bằng 0)",
                    cfg.weights,
                    sorted(unknown_classes),
                )

    # -- suy luận ---------------------------------------------------------
    def _predict(self, images: list[np.ndarray]) -> list[Any]:
        return list(
            self._model.predict(
                images,
                imgsz=self.cfg.imgsz,
                conf=self.cfg.conf,
                iou=self.cfg.iou,
                device=self.cfg.device,
                verbose=False,
            )
        )

    def _parse(self, result: Any) -> list[tuple[str, float, np.ndarray]]:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy, conf, cls = _to_numpy(boxes.xyxy), _to_numpy(boxes.conf), _to_numpy(boxes.cls)
        names = result.names
        out = []
        for b, c, k in zip(xyxy, conf, cls, strict=True):
            label = str(names[int(k)])
            if label in self._allowed:
                out.append((label, float(c), b.astype(np.float64)))
        return out

    def _detect_tiled(
        self, frame: np.ndarray, t: TilingConfig
    ) -> list[tuple[str, float, np.ndarray]]:
        h, w = frame.shape[:2]
        origins = tile_origins(h, w, t.slice_size, t.overlap_ratio)
        crops = [frame[y0 : y0 + t.slice_size, x0 : x0 + t.slice_size] for x0, y0 in origins]
        offsets = list(origins)
        images = crops
        if t.include_full_frame:
            images = [frame, *crops]
            offsets = [(0, 0), *origins]
        merged: list[tuple[str, float, np.ndarray]] = []
        for res, (x0, y0) in zip(self._predict(images), offsets, strict=True):
            for label, conf, box in self._parse(res):
                merged.append((label, conf, box + np.array([x0, y0, x0, y0], dtype=np.float64)))
        kept: list[tuple[str, float, np.ndarray]] = []
        for label in {m[0] for m in merged}:
            group = [m for m in merged if m[0] == label]
            idx = nms(
                np.stack([g[2] for g in group]), np.array([g[1] for g in group]), self.cfg.iou
            )
            kept += [group[i] for i in idx]
        return kept

    def _to_detections(
        self, raw: list[tuple[str, float, np.ndarray]], frame: np.ndarray
    ) -> list[Detection]:
        h, w = frame.shape[:2]
        dets = [
            Detection(
                cls=YoloClass(label),
                conf=min(max(conf, 0.0), 1.0),
                xyxy=_clip_box(box, w, h),
            )
            for label, conf, box in raw
        ]
        return sorted(dets, key=lambda d: -d.conf)

    def detect_batch(
        self, frames: Sequence[np.ndarray], timestamps: Sequence[float] | None = None
    ) -> list[list[Detection] | None]:
        """Phát hiện trên nhiều khung; đo độ trễ tổng và trung bình mỗi khung."""
        del timestamps
        t0 = time.perf_counter()
        out: list[list[Detection] | None] = []
        if self.cfg.tiling.enabled:
            for f in frames:
                out.append(self._to_detections(self._detect_tiled(f, self.cfg.tiling), f))
        else:
            results = self._predict(list(frames))
            for f, r in zip(frames, results, strict=True):
                out.append(self._to_detections(self._parse(r), f))
        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
        self.last_latency_per_frame_ms = self.last_latency_ms / max(1, len(frames))
        return out

    def detect(
        self, frame_bgr: np.ndarray, timestamp_sec: float | None = None
    ) -> list[Detection] | None:
        """Phát hiện trên một khung."""
        return self.detect_batch(
            [frame_bgr], [timestamp_sec] if timestamp_sec is not None else None
        )[0]


# --------------------------------------------------------------------------- YOLO giả


class MockYoloDetector:
    """Detector giả lập theo ``DemoScene``; không đọc nội dung ảnh.

    Hộp được đặt theo hình học khuôn mặt giả lập (cùng nguồn với ``MockMediaPipe``) nên khoảng
    cách tới tâm miệng nhất quán giữa hai khối. Khi cảnh báo mất YOLO, trả về ``None``.
    """

    name = "mock-yolo"

    def __init__(self, cfg: MockConfig, scene: DemoScene | None = None) -> None:
        self.cfg = cfg
        self.scene = scene or DemoScene(cfg)
        self.last_latency_ms = 0.0
        self._clock: Callable[[], float] = time.perf_counter
        self._frame_counter = 0

    def detect_batch(
        self, frames: Sequence[np.ndarray], timestamps: Sequence[float] | None = None
    ) -> list[list[Detection] | None]:
        """Phát hiện giả lập cho nhiều khung."""
        ts = timestamps if timestamps is not None else [None] * len(frames)
        return [self.detect(f, t) for f, t in zip(frames, ts, strict=True)]

    def detect(
        self, frame_bgr: np.ndarray, timestamp_sec: float | None = None
    ) -> list[Detection] | None:
        """Phát hiện giả lập cho một khung (``timestamp_sec`` mặc định = đếm khung / 20)."""
        t0 = self._clock()
        if timestamp_sec is None:
            timestamp_sec = self._frame_counter / 20.0
        self._frame_counter += 1
        st = self.scene.state(timestamp_sec)
        out: list[Detection] | None
        if not st.yolo_available:
            out = None
        else:
            out = self._detections(st, frame_bgr.shape[1], frame_bgr.shape[0])
        self.last_latency_ms = (self._clock() - t0) * 1000.0
        return out

    def _detections(self, st: Any, width: int, height: int) -> list[Detection]:
        g = self.cfg.geometry
        iod = g.iod_rel_height * height
        cx, cy = g.face_center[0] * width, g.face_center[1] * height
        mouth = np.array([cx, cy + g.mouth_dy_iod * iod])
        rng = np.random.default_rng([self.cfg.seed, int(round(st.t * 1000))])

        def box(center: np.ndarray, half: float) -> tuple[float, float, float, float]:
            return _clip_box(
                (center[0] - half, center[1] - half, center[0] + half, center[1] + half),
                width,
                height,
            )

        def conf(base: float) -> float:
            return float(np.clip(base + rng.normal(0.0, 0.02), 0.0, 1.0))

        def lerp(far: tuple[float, float], near: tuple[float, float], u: float) -> np.ndarray:
            off = (1 - u) * np.array(far) + u * np.array(near)
            return mouth + off * iod

        dets: list[Detection] = []
        if st.pill_visible:
            c = lerp((1.2, 1.0), (0.05, 0.1), st.pill_near)
            dets.append(Detection(cls=YoloClass.PILL, conf=conf(0.85), xyxy=box(c, 0.12 * iod)))
        if st.cup_visible:
            c = lerp((1.8, 2.0), (0.0, 0.3), st.cup_near)
            dets.append(Detection(cls=YoloClass.CUP, conf=conf(0.85), xyxy=box(c, 0.4 * iod)))
        if st.container_visible:
            c = lerp((2.0, 2.2), (2.0, 2.2), 0.0)
            dets.append(
                Detection(cls=YoloClass.BLISTER_PACK, conf=conf(0.8), xyxy=box(c, 0.35 * iod))
            )
        return sorted(dets, key=lambda d: -d.conf)
