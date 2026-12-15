"""Xử lý file video -> Event JSON (+ video chú thích tùy chọn).

    video -> lấy mẫu 20 FPS -> YOLO + MediaPipe -> đặc trưng khung -> ``SessionPipeline``
          -> (VLM cho ca mơ hồ, ảnh khung then chốt đọc lại từ video, mặt được làm mờ)
          -> Event JSON (``EventEmitter``) -> cảnh báo (``AlertDispatcher``)

Cả video được coi là MỘT phiên. Không lưu video thô; video chú thích chỉ ghi khi có ``annotate``.
``timestamp_start`` của sự kiện = thời điểm bắt đầu xử lý (múi giờ của lịch), vì tệp video không
cho biết giờ quay một cách tin cậy.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from medtrack.alerts import AlertDispatcher
from medtrack.config import AppConfig
from medtrack.events.emitter import EventEmitter
from medtrack.fusion.keyframes import KeyFrame
from medtrack.perception.mp_extractor import MPExtractor
from medtrack.perception.yolo_detector import Detector
from medtrack.runtime.session import SessionOutput, SessionPipeline
from medtrack.schemas import OUTCOME_TEXT_VI
from medtrack.train.extract_keypoints import ExtractionResult, extract_clip
from medtrack.vlm.base import KeyframeImage


@dataclass
class OfflineResult:
    """Kết quả chạy offline một video."""

    output: SessionOutput
    event_path: Path
    extraction: ExtractionResult
    annotated: Path | None


def read_native_frames(video: str | Path, native_indices: list[int]) -> dict[int, np.ndarray]:
    """Đọc lại một số khung gốc theo chỉ số (dùng cho khung then chốt gửi VLM)."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    out: dict[int, np.ndarray] = {}
    try:
        for idx in sorted(set(native_indices)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if ok:
                out[idx] = frame
    finally:
        cap.release()
    return out


def write_annotated(
    video: str | Path,
    out_path: str | Path,
    ext: ExtractionResult,
    out: SessionOutput,
    cfg: AppConfig,
) -> Path:
    """Video chú thích ở FPS lấy mẫu: trạng thái FSM theo khung + kết luận cuối."""
    import cv2

    from medtrack.io.video import iter_sampled_frames

    states = out.analysis.fsm.states
    text_final = f"{out.decision.outcome.value}: {OUTCOME_TEXT_VI[out.decision.outcome]}"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    try:
        for sf in iter_sampled_frames(
            video, cfg.video.fps, cfg.video.assume_native_fps, max_frames=ext.n_frames
        ):
            img = sf.frame_bgr.copy()
            if writer is None:
                h, w = img.shape[:2]
                writer = cv2.VideoWriter(
                    str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), ext.fps, (w, h)
                )
            st = states[sf.index].value if sf.index < len(states) else states[-1].value
            for y, txt in ((30, f"FSM: {st}"), (60, f"t={sf.timestamp_sec:.1f}s")):
                cv2.putText(img, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(
                img, text_final.encode("ascii", "replace").decode(), (10, img.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
            )  # fmt: skip
            writer.write(img)
    finally:
        if writer is not None:
            writer.release()
    return out_path


def run_offline(
    video: str | Path,
    cfg: AppConfig,
    pipeline: SessionPipeline,
    detector: Detector | None,
    mp_extractor: MPExtractor | None,
    emitter: EventEmitter,
    alerts: AlertDispatcher | None = None,
    session_id: str | None = None,
    annotate: str | Path | None = None,
    max_frames: int | None = None,
) -> OfflineResult:
    """Chạy toàn bộ đường ống trên một video và ghi Event JSON."""
    start = datetime.now(ZoneInfo(cfg.schedule.timezone))
    ext = extract_clip(video, detector, mp_extractor, cfg, max_frames=max_frames)
    if ext.n_frames == 0:
        raise ValueError(f"Không đọc được khung nào từ video: {video}")
    analysis = pipeline.analyze(ext.features, ext.masks.astype(np.float32), ext.fps)

    cache: dict[int, np.ndarray] = {}

    def image_fn(k: KeyFrame) -> KeyframeImage:
        native = int(ext.native_indices[min(k.frame_idx, ext.n_frames - 1)])
        if native not in cache:
            cache.update(read_native_frames(video, [native]))
        i = min(k.frame_idx, ext.n_frames - 1)
        boxes = ext.face_boxes[i] if i < len(ext.face_boxes) else None
        return KeyframeImage(cache.get(native), f"{k.kind} at {k.timestamp_sec:.1f}s", boxes)

    sid = session_id or f"{Path(video).stem}_{start.strftime('%Y%m%dT%H%M%S')}"
    out = pipeline.decide(analysis, image_fn=image_fn, session_id=sid, start=start)
    assert out.event is not None
    path = emitter.emit(out.event)
    if alerts is not None:
        alerts.dispatch(out.event)
    annotated = write_annotated(video, annotate, ext, out, cfg) if annotate else None
    return OfflineResult(out, path, ext, annotated)
