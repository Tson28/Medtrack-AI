"""Chạy YOLO + MediaPipe trên video, tính đặc trưng khung và lưu theo clip (.npz).

Mỗi clip ghi ``<clip_id>.npz`` (features, masks, fps, timestamps, native_indices, feature_names,
source) và ``<clip_id>.meta.json`` (backend, thông tin video, độ trễ từng khối, FPS trung bình).
KHÔNG lưu khung hình/video thô. Nhãn hành động không nằm ở đây: lấy từ annotations.csv.

Lưu ý: định dạng là .npz (một tệp, không cần pandas) thay vì .parquet; xem docs/ASSUMPTIONS.md.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from medtrack.config import AppConfig
from medtrack.data.annotations import ClipArrays, save_clip_npz
from medtrack.features.frame_features import FrameFeatureExtractor
from medtrack.features.spec import FEATURE_NAMES, GROUPS
from medtrack.io.video import VideoInfo, iter_sampled_frames, probe_video
from medtrack.perception.mp_extractor import (
    MediaPipeExtractor,
    MockMediaPipe,
    MPExtractor,
    MPResult,
)
from medtrack.perception.scene import DemoScene
from medtrack.perception.yolo_detector import Detector, MockYoloDetector, YoloDetector
from medtrack.runinfo import snapshot_run
from medtrack.timing import StageStats, StageTimer


@dataclass
class ExtractionResult:
    """Kết quả trích xuất một clip."""

    features: np.ndarray  # (N, 27) float32
    masks: np.ndarray  # (N, 4) uint8
    timestamps: np.ndarray  # (N,) giây (thời điểm thật trong video)
    native_indices: np.ndarray  # (N,) chỉ số khung gốc
    fps: float  # FPS lấy mẫu thực tế
    video: VideoInfo
    wall_sec: float
    stage_stats: list[StageStats]
    backends: dict[str, str]
    mask_rate: dict[str, float] = field(default_factory=dict)
    # Hộp mặt pixel theo khung (để làm mờ trước khi gửi VLM): [] = đã dò, không có mặt;
    # None = không chạy MediaPipe. Không lưu vào .npz.
    face_boxes: list[list[tuple[float, float, float, float]] | None] = field(default_factory=list)

    @property
    def n_frames(self) -> int:
        """Số khung đã xử lý."""
        return int(self.features.shape[0])

    @property
    def avg_fps(self) -> float:
        """FPS trung bình của cả đường ống = số khung / thời gian thực (gồm đọc video)."""
        return self.n_frames / self.wall_sec if self.wall_sec > 0 else 0.0

    @property
    def is_mock(self) -> bool:
        """Có khối nào là giả lập."""
        return any("mock" in v for v in self.backends.values())


def face_boxes_px(mp: MPResult | None) -> list[tuple[float, float, float, float]]:
    """Hộp bao (pixel) của khuôn mặt MediaPipe; [] nếu không thấy mặt."""
    if mp is None or mp.face is None:
        return []
    w, h = mp.image_size
    lm = np.asarray(mp.face.landmarks)
    x, y = lm[:, 0] * w, lm[:, 1] * h
    return [(float(x.min()), float(y.min()), float(x.max()), float(y.max()))]


def build_backends(
    cfg: AppConfig, detector: str = "yolo", mediapipe: str = "real"
) -> tuple[Detector | None, MPExtractor | None]:
    """Tạo detector và MediaPipe theo lựa chọn: yolo|mock|none và real|mock|none.

    Hai bản giả lập dùng chung một ``DemoScene`` nên nhất quán với nhau.
    """
    scene = DemoScene(cfg.mock) if "mock" in (detector, mediapipe) else None
    det: Detector | None
    if detector == "yolo":
        det = YoloDetector(cfg.yolo)
    elif detector == "mock":
        det = MockYoloDetector(cfg.mock, scene)
    elif detector == "none":
        det = None
    else:
        raise ValueError(f"detector không hợp lệ: {detector!r}")
    mp: MPExtractor | None
    if mediapipe == "real":
        mp = MediaPipeExtractor(cfg.mediapipe)
    elif mediapipe == "mock":
        mp = MockMediaPipe(cfg.mock, scene)
    elif mediapipe == "none":
        mp = None
    else:
        raise ValueError(f"mediapipe không hợp lệ: {mediapipe!r}")
    return det, mp


def extract_clip(
    video_path: str | Path,
    detector: Detector | None,
    mp_extractor: MPExtractor | None,
    cfg: AppConfig,
    max_frames: int | None = None,
) -> ExtractionResult:
    """Xử lý một video: đọc → YOLO → MediaPipe → đặc trưng, đo độ trễ từng khối."""
    info = probe_video(video_path, cfg.video.fps, cfg.video.assume_native_fps)
    limit = max_frames if max_frames is not None else cfg.video.max_frames
    extractor = FrameFeatureExtractor(cfg, fps=info.effective_fps)
    timer = StageTimer(warmup=cfg.runtime.latency_warmup_frames)
    feats: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    stamps: list[float] = []
    native: list[int] = []
    faces: list[list[tuple[float, float, float, float]] | None] = []

    frames = iter_sampled_frames(
        video_path, cfg.video.fps, cfg.video.assume_native_fps, max_frames=limit
    )
    t_start = time.perf_counter()
    while True:
        t_frame = time.perf_counter()
        with timer.time("read"):
            sf = next(frames, None)
        if sf is None:
            break
        dets = None
        if detector is not None:
            with timer.time("yolo"):
                dets = detector.detect(sf.frame_bgr, sf.timestamp_sec)
        mp = None
        if mp_extractor is not None:
            with timer.time("mediapipe"):
                mp = mp_extractor.process(sf.frame_bgr, int(round(sf.timestamp_sec * 1000)))
            for name, ms in mp_extractor.last_timings.items():
                timer.add(name, ms)
        with timer.time("features"):
            res = extractor.update(dets, mp)
        timer.add("total", (time.perf_counter() - t_frame) * 1000.0)
        faces.append(face_boxes_px(mp) if mp_extractor is not None else None)
        feats.append(res.values)
        masks.append(res.mask)
        stamps.append(sf.timestamp_sec)
        native.append(sf.native_index)
    wall = time.perf_counter() - t_start
    if mp_extractor is not None:
        mp_extractor.close()

    n = len(feats)
    features = np.stack(feats) if n else np.zeros((0, len(FEATURE_NAMES)), np.float32)
    mask_arr = np.stack(masks) if n else np.zeros((0, len(GROUPS)), np.uint8)
    return ExtractionResult(
        features=features.astype(np.float32),
        masks=mask_arr.astype(np.uint8),
        timestamps=np.asarray(stamps, dtype=np.float64),
        native_indices=np.asarray(native, dtype=np.int64),
        fps=info.effective_fps,
        video=info,
        wall_sec=wall,
        stage_stats=timer.stats(),
        backends={
            "yolo": detector.name if detector else "none",
            "mediapipe": mp_extractor.name if mp_extractor else "none",
        },
        mask_rate={g: float(mask_arr[:, i].mean()) if n else 0.0 for i, g in enumerate(GROUPS)},
        face_boxes=faces,
    )


def save_extraction(
    result: ExtractionResult, out_dir: str | Path, clip_id: str, video_name: str
) -> tuple[Path, Path]:
    """Ghi ``<clip_id>.npz`` và ``<clip_id>.meta.json`` vào ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    npz = out / f"{clip_id}.npz"
    clip = ClipArrays(result.features, result.masks, None, result.fps)
    save_clip_npz(
        npz,
        clip,
        FEATURE_NAMES,
        extra={
            "timestamps": result.timestamps,
            "native_indices": result.native_indices,
            "source": "mock" if result.is_mock else "real",
        },
    )
    meta: dict[str, Any] = {
        "clip_id": clip_id,
        "video_name": video_name,
        "mock": result.is_mock,
        "backends": result.backends,
        "n_frames": result.n_frames,
        "effective_fps": result.fps,
        "native_fps": result.video.native_fps,
        "native_fps_declared": result.video.fps_declared,
        "video_size": [result.video.width, result.video.height],
        "wall_sec": result.wall_sec,
        "avg_fps": result.avg_fps,
        "mask_rate": result.mask_rate,
        "latency_ms": {
            s.name: {
                "n": s.count,
                "mean": s.mean_ms,
                "p50": s.p50_ms,
                "p95": s.p95_ms,
                "max": s.max_ms,
            }
            for s in result.stage_stats
        },
    }
    meta_path = out / f"{clip_id}.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return npz, meta_path


def run_extract(
    video: str | Path,
    out_dir: str | Path,
    cfg: AppConfig,
    clip_id: str | None = None,
    detector: str = "yolo",
    mediapipe: str = "real",
    max_frames: int | None = None,
) -> tuple[ExtractionResult, Path]:
    """Trích xuất một video và ghi kết quả + cấu hình/git hash vào ``out_dir``."""
    video = Path(video)
    det, mp = build_backends(cfg, detector, mediapipe)
    result = extract_clip(video, det, mp, cfg, max_frames=max_frames)
    cid = clip_id or video.stem
    npz, _ = save_extraction(result, out_dir, cid, video.name)
    snapshot_run(cfg, Path(out_dir) / "run", command=f"medtrack extract --video {video.name}")
    return result, npz
