"""Chạy thời gian thực: webcam (hoặc nguồn video), hàng đợi, VLM bất đồng bộ, lịch uống thuốc.

Luồng:
    luồng đọc khung  --(hàng đợi giới hạn, bỏ khung CŨ NHẤT khi đầy)-->  vòng lặp chính
    vòng lặp chính: YOLO + MediaPipe -> đặc trưng -> cửa sổ trượt -> TCN -> FSM theo luồng
      - FSM rời IDLE: bắt đầu phiên, báo bộ lập lịch
      - FSM kết luận (hoặc phiên quá ``runtime.max_session_sec``): chạy lại ``SessionPipeline``
        trên bộ đệm của phiên (cùng kết quả với chế độ offline), decision gate;
        cần VLM thì gửi vào ThreadPoolExecutor và KHÔNG chờ: vòng lặp chỉ kiểm tra future xong
        chưa ở mỗi vòng, xong mới phát Event JSON + cảnh báo.
      - mỗi vòng: ``DoseScheduler.tick`` (MISSED khi hết cửa sổ mà không có phiên).
    Ctrl+C: dừng luồng đọc, kết thúc phiên đang dở (hết clip), chờ VLM còn treo tối đa
    ``vlm.timeout_sec``, giải phóng camera.

Khi IDLE chỉ giữ ``windowing.size_frames`` khung gần nhất làm đệm trước phiên, nên bộ nhớ không
tăng khi chờ lâu. Ảnh cho VLM: chỉ khi VLM bật, lưu JPEG thu nhỏ mỗi giây và ở mỗi lần FSM chuyển
trạng thái; khung then chốt lấy ảnh đã lưu gần nhất.
"""

from __future__ import annotations

import contextlib
import logging
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Protocol
from zoneinfo import ZoneInfo

import numpy as np

from medtrack.alerts import AlertDispatcher
from medtrack.config import AppConfig
from medtrack.events.emitter import EventEmitter, missed_dose_event
from medtrack.features.frame_features import FrameFeatureExtractor
from medtrack.features.windowing import StreamingWindower
from medtrack.fsm.state_machine import MedicationFSM, observation_from_vector
from medtrack.fusion.keyframes import KeyFrame
from medtrack.perception.mp_extractor import MPExtractor
from medtrack.perception.yolo_detector import Detector
from medtrack.runtime.session import SessionAnalysis, SessionPipeline
from medtrack.schedule.scheduler import DoseScheduler
from medtrack.schemas import FSMState, SessionEvent, VLMResult
from medtrack.timing import StageTimer
from medtrack.train.extract_keypoints import face_boxes_px
from medtrack.vlm.base import KeyframeImage

log = logging.getLogger(__name__)


class FrameSource(Protocol):
    """Nguồn khung (cv2.VideoCapture thỏa giao diện này)."""

    def read(self) -> tuple[bool, np.ndarray | None]: ...
    def release(self) -> None: ...


CAMERA_HINT = (
    "Không đọc được hình từ camera. Kiểm tra: ứng dụng khác (Zoom, Teams, Zalo, Camera) đang dùng "
    "camera; Windows Settings > Privacy & security > Camera cho phép ứng dụng desktop; nắp che "
    "hoặc phím tắt tắt camera; thử số camera khác (1, 2)."
)


def open_camera(index: int, windows: bool | None = None, capture_cls=None) -> FrameSource:  # noqa: ANN001
    """Mở camera và đọc thử một khung. Trên Windows, backend mặc định (MSMF) đôi khi mở được
    nhưng không lấy được hình ("can't grab frame"); khi đó thử lại bằng DirectShow."""
    import os

    import cv2

    cls = capture_cls or cv2.VideoCapture
    windows = os.name == "nt" if windows is None else windows
    cap = cls(index)
    if cap.isOpened() and cap.read()[0]:
        return cap
    cap.release()
    if windows and hasattr(cv2, "CAP_DSHOW"):
        cap = cls(index, cv2.CAP_DSHOW)
        if cap.isOpened() and cap.read()[0]:
            log.info("Camera %d: MSMF không lấy được hình, dùng DirectShow", index)
            return cap
        cap.release()
    raise RuntimeError(CAMERA_HINT)


def open_source(source: str) -> tuple[FrameSource, float | None]:
    """Mở webcam (chuỗi số, vd "0") hoặc tệp video; trả (nguồn, FPS gốc nếu là tệp)."""
    import cv2

    if source.isdigit():
        return open_camera(int(source)), None
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được nguồn video: {source}")
    return cap, (cap.get(cv2.CAP_PROP_FPS) or None)


@dataclass
class RealtimeStats:
    """Thống kê một lần chạy."""

    frames_read: int = 0
    frames_processed: int = 0
    frames_dropped: int = 0
    sessions: int = 0
    events: list[SessionEvent] = field(default_factory=list)
    wall_sec: float = 0.0
    stage_stats: list = field(default_factory=list)
    vlm: dict = field(default_factory=dict)
    alerts_sent: int = 0
    alerts_suppressed: int = 0

    @property
    def fps(self) -> float:
        return self.frames_processed / self.wall_sec if self.wall_sec > 0 else 0.0


@dataclass
class _Pending:
    analysis: SessionAnalysis
    prep: object
    keyframes: list[KeyFrame]
    session_id: str
    start: datetime
    future: Future[VLMResult | None]


class RealtimeRunner:
    """Vòng lặp thời gian thực. ``source_time=True``: thời gian lấy theo khung của tệp (test/
    tệp video), không theo đồng hồ thật."""

    def __init__(
        self,
        cfg: AppConfig,
        pipeline: SessionPipeline,
        detector: Detector | None,
        mp_extractor: MPExtractor | None,
        emitter: EventEmitter,
        alerts: AlertDispatcher | None = None,
        scheduler: DoseScheduler | None = None,
        start_time: datetime | None = None,
        source_time: bool = False,
    ) -> None:
        self.cfg = cfg
        self.pipeline = pipeline
        self.detector = detector
        self.mp = mp_extractor
        self.emitter = emitter
        self.alerts = alerts
        self.scheduler = scheduler
        self.tz = ZoneInfo(cfg.schedule.timezone)
        self.start_time = start_time or datetime.now(self.tz)
        self.source_time = source_time
        self.stats = RealtimeStats()
        self.timer = StageTimer(warmup=cfg.runtime.latency_warmup_frames)
        self._stop = threading.Event()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vlm")
        self._pending: list[_Pending] = []
        self._reset_session()

    # ------------------------------------------------------------------ phiên

    def _reset_session(self) -> None:
        size = self.cfg.windowing.size_frames
        self.fsm = MedicationFSM(self.cfg)
        self.windower = StreamingWindower(self.cfg)
        self.extractor = FrameFeatureExtractor(self.cfg)
        self.buf: deque[np.ndarray] = deque(maxlen=size)  # đệm trước phiên khi IDLE
        self.session_start: datetime | None = None
        self.session_t0 = 0.0
        self.t_rel = 0.0
        self.probs: np.ndarray | None = None
        self.snapshots: dict[int, tuple[bytes, list | None]] = {}
        self._last_snap_t = -1e9

    def _now(self, t_src: float) -> datetime:
        return (
            self.start_time + timedelta(seconds=t_src)
            if self.source_time
            else datetime.now(self.tz)
        )

    def _emit(self, event: SessionEvent) -> None:
        self.emitter.emit(event)
        self.stats.events.append(event)
        if self.alerts is not None:
            self.alerts.dispatch(event)

    def _snapshot(
        self, idx: int, frame: np.ndarray, t: float, force: bool, faces: list | None
    ) -> None:
        if self.pipeline.vlm is None or (not force and t - self._last_snap_t < 1.0):
            return
        import cv2

        h, w = frame.shape[:2]
        s = min(1.0, self.cfg.vlm.keyframes.image_max_side / max(h, w))
        small = cv2.resize(frame, (round(w * s), round(h * s))) if s < 1 else frame
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            boxes = None if faces is None else [tuple(v * s for v in b) for b in faces]
            self.snapshots[idx] = (buf.tobytes(), boxes)
            self._last_snap_t = t

    def _image_fn(
        self, snaps: dict[int, tuple[bytes, list | None]]
    ) -> Callable[[KeyFrame], KeyframeImage]:
        import cv2

        def fn(k: KeyFrame) -> KeyframeImage:
            note = f"{k.kind} at {k.timestamp_sec:.1f}s"
            if not snaps:
                return KeyframeImage(None, note)
            idx = min(snaps, key=lambda i: abs(i - k.frame_idx))
            data, boxes = snaps[idx]
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            return KeyframeImage(img, note, boxes)

        return fn

    def _finish_session(self, t_src: float) -> None:
        """Kết luận phiên hiện tại bằng SessionPipeline trên bộ đệm; VLM bất đồng bộ nếu cần."""
        arr = np.stack(list(self.buf)) if self.buf else None
        start = self.session_start or self._now(t_src)
        snaps = dict(self.snapshots)
        self._reset_session()
        if arr is None or len(arr) == 0:
            return
        from medtrack.features.spec import NUM_FEATURES

        self.stats.sessions += 1
        sid = f"live_{start.strftime('%Y%m%dT%H%M%S')}_{self.stats.sessions:03d}"
        fps = self.cfg.video.fps
        a = self.pipeline.analyze(arr[:, :NUM_FEATURES], arr[:, NUM_FEATURES:], fps)
        prep = self.pipeline.gate.prepare(a.inputs)
        kfs = self.pipeline.keyframes(a)
        if prep.wants_vlm and self.pipeline.vlm is not None:
            fut = self._executor.submit(self.pipeline.call_vlm, kfs, self._image_fn(snaps))
            if self.cfg.runtime.vlm_async:
                self._pending.append(_Pending(a, prep, kfs, sid, start, fut))
                return
            vlm = fut.result()
        else:
            vlm = None
        self._finalize(a, prep, kfs, sid, start, vlm)

    def _finalize(self, a, prep, kfs, sid, start, vlm) -> None:  # noqa: ANN001
        from medtrack.runtime.session import SessionOutput

        out = SessionOutput(a, prep, self.pipeline.gate.finalize(prep, vlm), kfs)
        self._emit(self.pipeline.event(out, sid, start))

    def _poll_pending(self, wait: float | None = None) -> None:
        still = []
        for p in self._pending:
            if wait is not None:
                with contextlib.suppress(Exception):  # VLM lỗi -> coi như không có p_vlm
                    p.future.result(timeout=wait)
            if p.future.done():
                try:
                    vlm = p.future.result()
                except Exception:  # noqa: BLE001
                    vlm = None
                self._finalize(p.analysis, p.prep, p.keyframes, p.session_id, p.start, vlm)
            else:
                still.append(p)
        self._pending = still

    def _tick_schedule(self, now: datetime) -> None:
        if self.scheduler is None:
            return
        for slot in self.scheduler.tick(now):
            ev = missed_dose_event(
                f"{slot.key}_missed", slot.start, slot.end, slot.name, self.pipeline.versions()
            )
            self._emit(ev)

    # ------------------------------------------------------------------ vòng lặp

    def _reader(self, source: FrameSource, q: queue.Queue, native_fps: float | None,
                max_frames: int | None) -> None:  # fmt: skip
        """Đọc khung, lấy mẫu về cfg.video.fps, đẩy vào hàng đợi (bỏ khung cũ nhất khi đầy)."""
        target = self.cfg.video.fps
        step = 1.0 / target
        next_t = 0.0
        t0 = time.monotonic()
        n_read = 0
        n_put = 0
        try:
            while not self._stop.is_set():
                ok, frame = source.read()
                if not ok or frame is None:
                    break
                n_read += 1
                t = (n_read - 1) / native_fps if native_fps else time.monotonic() - t0
                if t + 1e-9 < next_t:
                    continue
                next_t += step
                if q.full():
                    try:
                        q.get_nowait()
                        self.stats.frames_dropped += 1
                    except queue.Empty:
                        pass
                q.put((t, frame))
                n_put += 1
                if max_frames is not None and n_put >= max_frames:
                    break
                if native_fps:  # tệp: không đọc nhanh hơn vòng xử lý quá nhiều
                    while q.full() and not self._stop.is_set():
                        time.sleep(0.001)
        finally:
            self.stats.frames_read = n_read
            # Không bao giờ chặn ở đây (vòng lặp chính có thể đã dừng): bỏ khung cũ nhất nếu đầy.
            while True:
                try:
                    q.put_nowait(None)
                    break
                except queue.Full:
                    with contextlib.suppress(queue.Empty):
                        q.get_nowait()

    def _process(self, idx: int, t: float, frame: np.ndarray) -> None:
        t_frame = time.perf_counter()
        dets = None
        if self.detector is not None:
            with self.timer.time("yolo"):
                dets = self.detector.detect(frame, t)
        mp = None
        if self.mp is not None:
            with self.timer.time("mediapipe"):
                mp = self.mp.process(frame, int(round(t * 1000)))
        with self.timer.time("features"):
            res = self.extractor.update(dets, mp)
            vec = np.concatenate([res.values, res.mask.astype(np.float32)])
        with self.timer.time("tcn"):
            win = self.windower.push(vec)
            if win is not None and self.pipeline.models.tcn is not None:
                from medtrack.models.tcn import predict_proba

                model, norm = self.pipeline.models.tcn
                self.probs = predict_proba(model, norm, win[None])[0]
        now = self._now(t)
        was_idle = self.fsm.state == FSMState.IDLE
        with self.timer.time("fsm"):
            n_tr = len(self.fsm.transitions)
            self.fsm.step(observation_from_vector(vec, t, self.probs))
        if self.session_start is None and was_idle and self.fsm.state != FSMState.IDLE:
            # Phiên bắt đầu: bỏ giới hạn đệm, ghi nhận với bộ lập lịch.
            self.buf = deque(self.buf)
            self.session_start = now - timedelta(seconds=len(self.buf) / self.cfg.video.fps)
            self.session_t0 = t
            if self.scheduler is not None:
                self.scheduler.session_started(now)
        self.buf.append(vec)
        local_idx = len(self.buf) - 1
        faces = face_boxes_px(mp) if self.mp is not None else None
        self._snapshot(local_idx, frame, t, len(self.fsm.transitions) != n_tr, faces)
        too_long = (
            self.session_start is not None
            and t - self.session_t0 > self.cfg.runtime.max_session_sec
        )
        if self.fsm.done or too_long:
            self._finish_session(t)
        self.timer.add("total", (time.perf_counter() - t_frame) * 1000.0)
        self._tick_schedule(now)

    def run(
        self,
        source: FrameSource,
        native_fps: float | None = None,
        max_frames: int | None = None,
        on_progress: Callable[[RealtimeStats], None] | None = None,
    ) -> RealtimeStats:
        """Chạy tới khi hết nguồn, đủ ``max_frames`` hoặc Ctrl+C."""
        q: queue.Queue = queue.Queue(maxsize=self.cfg.runtime.queue_maxsize)
        reader = threading.Thread(
            target=self._reader, args=(source, q, native_fps, max_frames), daemon=True
        )
        t_start = time.perf_counter()
        reader.start()
        last_t = 0.0
        try:
            while True:
                try:
                    item = q.get(timeout=0.5)
                except queue.Empty:
                    self._poll_pending()
                    if not self.source_time:
                        self._tick_schedule(datetime.now(self.tz))
                    continue
                if item is None:
                    break
                t, frame = item
                last_t = t
                self._process(self.stats.frames_processed, t, frame)
                self.stats.frames_processed += 1
                self._poll_pending()
                if (
                    on_progress
                    and self.stats.frames_processed % self.cfg.runtime.log_latency_every_n == 0
                ):
                    on_progress(self.stats)
        except KeyboardInterrupt:
            log.info("Nhận Ctrl+C: dừng an toàn")
        finally:
            self._stop.set()
            reader.join(timeout=2.0)
            if self.fsm.state != FSMState.IDLE:  # phiên đang dở: kết luận như hết clip
                self._finish_session(last_t)
            self._poll_pending(wait=self.cfg.vlm.timeout_sec)
            self._executor.shutdown(wait=False, cancel_futures=True)
            if self.mp is not None:
                self.mp.close()
            source.release()
            self.stats.wall_sec = time.perf_counter() - t_start
            self.stats.stage_stats = self.timer.stats()
            if self.pipeline.vlm is not None:
                self.stats.vlm = self.pipeline.vlm.stats.summary()
            if self.alerts is not None:
                self.stats.alerts_sent = self.alerts.sent
                self.stats.alerts_suppressed = self.alerts.suppressed
        return self.stats
