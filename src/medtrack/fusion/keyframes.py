"""Chọn 4-8 khung then chốt gửi VLM (và làm bằng chứng trong Event JSON).

Theo đặc tả: KHÔNG lấy đều theo thời gian mà lấy theo sự kiện của FSM:
    1. lúc thuốc rời tay / biến mất ở miệng (vào PILL_DISAPPEARED; nếu không có: vào HAND_TO_MOUTH)
    2. 1-2 khung khi ly gần miệng (đầu và giữa đoạn DRINKING đầu tiên)
    3. 1-2 khung trong pha nuốt (đầu và giữa đoạn SWALLOW_PHASE đầu tiên)
    4. 1 khung cuối phiên (thường là lúc mở miệng kiểm tra)
Thiếu so với ``min_frames`` (ví dụ phiên MISSED không có các sự kiện trên): bổ sung bằng khung có
xác suất cao nhất của pill_to_mouth / drink_water / swallow theo TCN, rồi mới tới điểm giữa của
khoảng trống lớn nhất (phương án cuối). Hai khung cách nhau < ``min_gap_sec`` được gộp.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from medtrack.config import VLMKeyframesConfig
from medtrack.fsm.state_machine import FSMResult
from medtrack.schemas import ACTION_INDEX, FSMState

S = FSMState
MIN_GAP_SEC = 0.25


@dataclass(frozen=True)
class KeyFrame:
    """Một khung then chốt."""

    frame_idx: int
    timestamp_sec: float
    kind: str


def _interval(fsm: FSMResult, state: FSMState) -> tuple[float, float] | None:
    """Khoảng thời gian của lần đầu ở ``state`` (tới lần chuyển kế tiếp hoặc hết phiên)."""
    trs = fsm.transitions
    for i, tr in enumerate(trs):
        if tr.dst == state:
            end = trs[i + 1].t if i + 1 < len(trs) else fsm.end_t
            return tr.t, max(tr.t, end)
    return None


def select_keyframes(
    fsm: FSMResult,
    n_frames: int,
    fps: float,
    cfg: VLMKeyframesConfig,
    window_probs: np.ndarray | None = None,
    window_end_frames: np.ndarray | None = None,
) -> list[KeyFrame]:
    """Danh sách khung then chốt, sắp theo thời gian, từ ``min_frames`` tới ``max_frames`` khung
    (ít hơn ``min_frames`` chỉ khi phiên quá ngắn)."""
    if n_frames <= 0:
        return []
    last = n_frames - 1

    def at(t: float, kind: str) -> KeyFrame:
        i = int(np.clip(round(t * fps), 0, last))
        return KeyFrame(i, i / fps, kind)

    cand: list[KeyFrame] = []  # theo thứ tự ưu tiên
    gone = _interval(fsm, S.PILL_DISAPPEARED) or _interval(fsm, S.HAND_TO_MOUTH)
    if gone:
        cand.append(at(gone[0], "pill_leaves_hand"))
    drink = _interval(fsm, S.DRINKING)
    if drink:
        cand.append(at(drink[0], "cup_near_mouth"))
    swallow = _interval(fsm, S.SWALLOW_PHASE)
    if swallow:
        cand.append(at(swallow[0], "swallow_phase"))
    cand.append(KeyFrame(min(last, round(fsm.end_t * fps)), min(last, round(fsm.end_t * fps)) / fps,
                         "session_end"))  # fmt: skip
    if drink and drink[1] - drink[0] > 2 * MIN_GAP_SEC:
        cand.append(at((drink[0] + drink[1]) / 2, "cup_near_mouth"))
    if swallow and swallow[1] - swallow[0] > 2 * MIN_GAP_SEC:
        cand.append(at((swallow[0] + swallow[1]) / 2, "swallow_phase"))
    if window_probs is not None and window_end_frames is not None and len(window_probs):
        for name in ("pill_to_mouth", "drink_water", "swallow"):
            j = int(np.argmax(window_probs[:, ACTION_INDEX[name]]))
            if window_probs[j, ACTION_INDEX[name]] >= 0.5:
                f = int(min(last, window_end_frames[j]))
                cand.append(KeyFrame(f, f / fps, f"tcn_peak:{name}"))

    chosen: list[KeyFrame] = []
    for kf in cand:
        if len(chosen) >= cfg.max_frames:
            break
        if all(abs(kf.timestamp_sec - c.timestamp_sec) >= MIN_GAP_SEC for c in chosen):
            chosen.append(kf)
    # Phương án cuối: điểm giữa khoảng trống lớn nhất.
    while len(chosen) < cfg.min_frames:
        times = sorted({0.0, last / fps, *(c.timestamp_sec for c in chosen)})
        gaps = [(b - a, (a + b) / 2) for a, b in zip(times, times[1:], strict=False)]
        if not gaps:
            break
        size, mid = max(gaps)
        if size < 2 * MIN_GAP_SEC:
            break
        chosen.append(at(mid, "gap_fill"))
    return sorted(chosen, key=lambda k: k.frame_idx)
