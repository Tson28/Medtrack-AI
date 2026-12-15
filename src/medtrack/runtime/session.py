"""Lõi xử lý một phiên, dùng chung cho offline, realtime, fit_fusion và test đầu-cuối.

Từ đặc trưng khung (T, 27) + mask (T, 4):
    cửa sổ -> TCN (nếu có) -> FSM (dùng xác suất hành động theo khung nếu có TCN)
    -> đặc trưng phiên -> mô hình khó nuốt (GBM/logistic; không có thì luật ngưỡng)
    -> decision gate (+ VLM cho ca mơ hồ) -> khung then chốt -> Event JSON.

Không có TCN (ablation A/B): FSM chỉ dùng bằng chứng hình học; chuỗi hành động cho đặc trưng phiên
được suy ra từ trạng thái FSM (``actions_from_fsm_states``), nên ho/nhổ không đếm được.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from medtrack.config import AppConfig
from medtrack.events.emitter import build_event
from medtrack.features.session_features import compute_session_features
from medtrack.features.windowing import make_windows, window_probs_to_frames, window_starts
from medtrack.fsm.state_machine import FSMResult, run_fsm_on_clip
from medtrack.fusion.decision_gate import (
    DecisionGate,
    GateDecision,
    GateInputs,
    GateParams,
    GatePrepared,
    StackingModel,
)
from medtrack.fusion.keyframes import KeyFrame, select_keyframes
from medtrack.models.difficulty import DifficultyModel, RuleModel, load_model, rule_flags
from medtrack.schemas import ACTION_INDEX, FSMState, SessionEvent, VLMResult
from medtrack.vlm.base import KeyframeImage, VLMBackend

_STATE_ACTION = {
    FSMState.PILL_IN_HAND: "pick_pill",
    FSMState.HAND_TO_MOUTH: "pill_to_mouth",
    FSMState.DRINKING: "drink_water",
    FSMState.SWALLOW_PHASE: "swallow",
}


def actions_from_fsm_states(states: list[FSMState], n_frames: int) -> np.ndarray:
    """Chuỗi hành động (T,) suy từ trạng thái FSM theo khung (khi không có TCN)."""
    idle = ACTION_INDEX["idle"]
    out = np.full(n_frames, idle, dtype=np.int64)
    for i, s in enumerate(states[:n_frames]):
        out[i] = ACTION_INDEX[_STATE_ACTION.get(s, "idle")]
    return out


# --------------------------------------------------------------------------- mô hình


@dataclass
class Models:
    """Các mô hình đã nạp (mọi thứ đều tùy chọn)."""

    tcn: Any | None = None  # (model, normalizer) của models.tcn
    difficulty: DifficultyModel | None = None
    stacking: StackingModel | None = None
    params: GateParams | None = None
    files: dict[str, str | None] = field(default_factory=dict)  # để ghi model_versions


def load_fusion_params(path: str | Path) -> tuple[StackingModel, GateParams]:
    """Đọc tệp fusion_params.json do fit_fusion ghi."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    p = d["params"]
    return StackingModel.from_dict(d["stacking"]), GateParams(
        float(p["tau_m"]), float(p["lam"]), int(p["k_consecutive"])
    )


def load_models(
    cfg: AppConfig,
    tcn: str | Path | None = None,
    difficulty: str | Path | None = None,
    fusion: str | Path | None = None,
) -> Models:
    """Nạp các mô hình từ tệp (None = không dùng). TCN cần torch."""
    m = Models(files={"tcn": None, "difficulty": None, "fusion": None})
    if tcn is not None:
        from medtrack.models.tcn import load_checkpoint

        model, norm, meta = load_checkpoint(str(tcn))
        if meta.get("window", {}).get("size_frames", cfg.windowing.size_frames) != (
            cfg.windowing.size_frames
        ):
            raise ValueError("Kích thước cửa sổ của checkpoint TCN khác cấu hình")
        m.tcn = (model, norm)
        m.files["tcn"] = str(tcn)
    if difficulty is not None:
        m.difficulty, meta = load_model(difficulty)
        m.files["difficulty"] = str(difficulty)
    if fusion is not None:
        m.stacking, m.params = load_fusion_params(fusion)
        m.files["fusion"] = str(fusion)
    return m


# --------------------------------------------------------------------------- phân tích


@dataclass
class SessionAnalysis:
    """Mọi bằng chứng trước decision gate."""

    n_frames: int
    fps: float
    fsm: FSMResult
    window_probs: np.ndarray | None
    window_end_frames: np.ndarray
    session_x: np.ndarray
    p_sess: float
    inputs: GateInputs


@dataclass
class SessionOutput:
    """Kết quả một phiên."""

    analysis: SessionAnalysis
    prepared: GatePrepared
    decision: GateDecision
    keyframes: list[KeyFrame]
    event: SessionEvent | None = None


ImageFn = Callable[[KeyFrame], KeyframeImage]


class SessionPipeline:
    """Xử lý phiên từ mảng đặc trưng. ``vlm`` None = không gọi VLM."""

    def __init__(self, cfg: AppConfig, models: Models | None = None, vlm: VLMBackend | None = None):
        self.cfg = cfg
        self.models = models or Models()
        self.vlm = vlm
        self.difficulty = self.models.difficulty or RuleModel(cfg.difficulty)
        self.gate = DecisionGate(cfg, self.models.stacking, self.models.params)

    def window_probs(self, features: np.ndarray, masks: np.ndarray, fps: float):
        """(xác suất cửa sổ hoặc None, chỉ số khung cuối của từng cửa sổ)."""
        wb = make_windows(features, masks, self.cfg, fps=fps)
        ends = wb.start_frames + self.cfg.windowing.size_frames - 1
        if self.models.tcn is None or len(wb) == 0:
            return None, ends
        from medtrack.models.tcn import predict_proba

        model, norm = self.models.tcn
        return predict_proba(model, norm, wb.x), ends

    def analyze(
        self,
        features: np.ndarray,
        masks: np.ndarray,
        fps: float,
        window_probs: np.ndarray | None = None,
        use_tcn: bool = True,
        frame_probs: np.ndarray | None = None,
    ) -> SessionAnalysis:
        """FSM + đặc trưng phiên + p_sess.

        ``window_probs`` / ``frame_probs`` cho trước thay cho TCN (test, "TCN hoàn hảo" từ nhãn).
        Mặc định xác suất theo khung suy từ xác suất cửa sổ.
        """
        n = features.shape[0]
        w = self.cfg.windowing
        wb_probs, ends = self.window_probs(features, masks, fps) if use_tcn else (None, None)
        if window_probs is not None:
            wb_probs = np.asarray(window_probs, dtype=np.float64)
            if ends is None or len(ends) != len(wb_probs):
                ends = window_starts(n, w.size_frames, w.stride_frames) + w.size_frames - 1
        if ends is None:
            ends = np.zeros(0, dtype=np.int64)
        if frame_probs is not None:
            frame_probs = np.asarray(frame_probs, dtype=np.float64)
        elif wb_probs is not None and len(wb_probs):
            frame_probs = window_probs_to_frames(
                wb_probs, ends - w.size_frames + 1, n, w.size_frames, w.stride_frames
            )
        fsm = run_fsm_on_clip(features, masks, fps, self.cfg, frame_probs)
        if frame_probs is not None:
            actions = frame_probs.argmax(axis=1)
        else:
            actions = actions_from_fsm_states(fsm.states, n)
        x = compute_session_features(features, masks, actions, fps, self.cfg)
        p_sess = float(self.difficulty.predict_proba(x[None, :])[0])
        inputs = GateInputs(
            fsm=fsm,
            window_probs=wb_probs,
            p_sess=p_sess,
            session_flags=rule_flags(x, self.cfg.difficulty),
        )
        return SessionAnalysis(n, fps, fsm, wb_probs, ends, x, p_sess, inputs)

    def keyframes(self, a: SessionAnalysis) -> list[KeyFrame]:
        return select_keyframes(
            a.fsm, a.n_frames, a.fps, self.cfg.vlm.keyframes, a.window_probs, a.window_end_frames
        )

    def call_vlm(self, kfs: list[KeyFrame], image_fn: ImageFn | None) -> VLMResult | None:
        """Gọi VLM với các khung then chốt (ảnh từ ``image_fn``; None = chỉ ghi chú)."""
        if self.vlm is None:
            return None
        frames = [
            image_fn(k) if image_fn else KeyframeImage(None, f"{k.kind} at {k.timestamp_sec:.1f}s")
            for k in kfs
        ]
        return self.vlm.verify(frames)

    def decide(
        self,
        a: SessionAnalysis,
        image_fn: ImageFn | None = None,
        session_id: str | None = None,
        start: datetime | None = None,
    ) -> SessionOutput:
        """Gate (+ VLM đồng bộ nếu cần) và Event JSON (nếu có ``session_id`` và ``start``)."""
        prep = self.gate.prepare(a.inputs)
        kfs = self.keyframes(a)
        vlm = self.call_vlm(kfs, image_fn) if prep.wants_vlm else None
        out = SessionOutput(a, prep, self.gate.finalize(prep, vlm), kfs)
        if session_id is not None and start is not None:
            out.event = self.event(out, session_id, start)
        return out

    def versions(self) -> dict[str, str]:
        from medtrack.events.emitter import model_versions

        v = model_versions(**self.models.files)
        v["vlm"] = "off" if self.vlm is None else f"{self.vlm.name}:{self.cfg.vlm.model}"
        v["difficulty_model"] = getattr(self.difficulty, "name", "rule")
        v["stacking"] = "fitted" if self.gate.stacking.fitted else "prior_untrained"
        return v

    def event(self, out: SessionOutput, session_id: str, start: datetime) -> SessionEvent:
        a = out.analysis
        return build_event(
            session_id,
            start,
            a.n_frames / a.fps if a.fps else 0.0,
            out.decision,
            a.fsm,
            out.keyframes,
            self.versions(),
        )
