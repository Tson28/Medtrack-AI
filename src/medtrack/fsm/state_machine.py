"""Máy trạng thái (FSM) uống thuốc và kiểm tra thứ tự hợp lệ.

Chuỗi trạng thái chính (configs/fsm.yaml):

    IDLE -> PREPARING -> PILL_IN_HAND -> HAND_TO_MOUTH -> PILL_DISAPPEARED
         -> DRINKING <-> SWALLOW_PHASE -> VERIFIED

Mỗi bước nhận một ``FSMObservation`` (đặc trưng của một khung, tùy chọn kèm xác suất hành động
từ TCN). FSM chạy được KHÔNG cần TCN (ablation A/B): khi ``action_probs`` là None, chỉ dùng bằng
chứng hình học (độ tin cậy viên thuốc/cốc, khoảng cách tới miệng).

Quy tắc chung
- Hysteresis cho viên thuốc: "thấy" khi ``pill_conf >= pill_present_conf``, chỉ "mất" khi
  ``pill_conf < pill_absent_conf``.
- Chống rung: một chuyển trạng thái chỉ được thực hiện khi điều kiện giữ ``min_state_frames``
  bước liên tiếp. Đếm sự kiện (ho, nhổ) cũng cần giữ chừng ấy bước.
- Timeout: ở quá ``timeouts_sec[state]`` giây thì xử lý theo ``TIMEOUT_ACTIONS``.
- Hết clip (``finalize``): kết luận theo trạng thái hiện tại (``END_OF_CLIP_OUTCOME``).

Theo đặc tả, FSM chỉ kết luận TAKEN / MISSED / SUSPECTED_NOT_SWALLOWED, kèm LÝ DO và các cờ
thứ tự. NEEDS_REVIEW do decision gate quyết định (khi bằng chứng mâu thuẫn); khó nuốt
(DIFFICULTY_SWALLOWING) do mô hình cấp phiên quyết định; FSM chỉ ghi các cờ (ho, thử lại, nhổ,
nhiều ngụm, kéo dài) để mô hình đó và decision gate dùng. Mọi kết luận đều là ƯỚC LƯỢNG.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from medtrack.config import AppConfig, FSMConfig
from medtrack.features.spec import FEATURE_INDEX, NUM_FEATURES, NUM_INPUT_DIMS
from medtrack.schemas import ACTION_INDEX, NUM_ACTIONS, DifficultyFlag, FSMState, Outcome

S = FSMState

#: Các cạnh được phép. Mọi chuyển trạng thái của FSM đều nằm trong tập này (có test).
ALLOWED_TRANSITIONS: frozenset[tuple[FSMState, FSMState]] = frozenset(
    {
        (S.IDLE, S.PREPARING),
        (S.PREPARING, S.PILL_IN_HAND),
        (S.PILL_IN_HAND, S.PREPARING),  # đặt thuốc xuống
        (S.PILL_IN_HAND, S.HAND_TO_MOUTH),
        (S.HAND_TO_MOUTH, S.PILL_IN_HAND),  # rút tay ra, thuốc vẫn trong tay
        (S.HAND_TO_MOUTH, S.PILL_DISAPPEARED),
        (S.PILL_DISAPPEARED, S.PILL_IN_HAND),  # thuốc xuất hiện lại
        (S.PILL_DISAPPEARED, S.DRINKING),
        (S.DRINKING, S.SWALLOW_PHASE),
        (S.SWALLOW_PHASE, S.DRINKING),  # thêm ngụm
        (S.SWALLOW_PHASE, S.VERIFIED),
        (S.SWALLOW_PHASE, S.HAND_TO_MOUTH),  # đưa thuốc lên miệng lần nữa (thử lại)
        (S.VERIFIED, S.DRINKING),  # thêm ngụm sau khi đã nuốt
        (S.VERIFIED, S.HAND_TO_MOUTH),  # đưa thuốc lên miệng lần nữa (thử lại)
    }
)

#: Thứ tự chuẩn của chuỗi chính; dùng để báo bỏ qua bước.
MAIN_SEQUENCE: tuple[FSMState, ...] = (
    S.IDLE,
    S.PREPARING,
    S.PILL_IN_HAND,
    S.HAND_TO_MOUTH,
    S.PILL_DISAPPEARED,
    S.DRINKING,
    S.SWALLOW_PHASE,
    S.VERIFIED,
)


class OrderFlag(StrEnum):
    """Cờ thứ tự: bằng chứng xuất hiện sai thứ tự so với chuỗi chuẩn."""

    DRINK_BEFORE_PILL_GONE = "drink_before_pill_gone"  # uống nước khi thuốc vẫn còn trong tay
    PILL_REAPPEARED = "pill_reappeared"  # thuốc đã biến mất lại xuất hiện
    MOUTH_CHECK_BEFORE_SWALLOW = "mouth_check_before_swallow"  # mở miệng trước khi nuốt
    SWALLOW_INFERRED = "swallow_inferred"  # không thấy nuốt; suy ra do hết giờ SWALLOW_PHASE
    EVENT_OUT_OF_ORDER = "event_out_of_order"  # ho/nhổ trước khi thuốc lên miệng (không tính cờ)
    PILL_GONE_NO_DRINK = "pill_gone_no_drink"  # thuốc biến mất mà không thấy uống nước
    PILL_NOT_SEEN_GONE = "pill_not_seen_gone"  # thuốc lên miệng nhưng không thấy biến mất


#: Xử lý khi hết giờ: trạng thái kế tiếp (FSMState) hoặc kết luận cuối (Outcome).
TIMEOUT_ACTIONS: dict[FSMState, FSMState | Outcome] = {
    S.PREPARING: Outcome.MISSED,  # chuẩn bị mà không cầm thuốc
    S.PILL_IN_HAND: Outcome.MISSED,  # cầm thuốc mà không đưa lên miệng
    S.HAND_TO_MOUTH: Outcome.SUSPECTED_NOT_SWALLOWED,  # ở miệng lâu, không thấy thuốc biến mất
    S.PILL_DISAPPEARED: Outcome.SUSPECTED_NOT_SWALLOWED,  # thuốc biến mất, không uống nước
    S.DRINKING: S.SWALLOW_PHASE,  # coi như đã uống xong
    S.SWALLOW_PHASE: S.VERIFIED,  # không thấy nuốt -> suy ra (cờ SWALLOW_INFERRED)
    S.VERIFIED: Outcome.TAKEN,  # không mở miệng kiểm tra
}

#: Kết luận khi clip kết thúc ở trạng thái tương ứng.
END_OF_CLIP_OUTCOME: dict[FSMState, Outcome] = {
    S.IDLE: Outcome.MISSED,
    S.PREPARING: Outcome.MISSED,
    S.PILL_IN_HAND: Outcome.MISSED,
    S.HAND_TO_MOUTH: Outcome.SUSPECTED_NOT_SWALLOWED,
    S.PILL_DISAPPEARED: Outcome.SUSPECTED_NOT_SWALLOWED,
    S.DRINKING: Outcome.TAKEN,
    S.SWALLOW_PHASE: Outcome.TAKEN,
    S.VERIFIED: Outcome.TAKEN,
}

#: Từ các trạng thái này trở đi thuốc đã lên miệng ít nhất một lần (ho/nhổ được tính là cờ).
_AFTER_MOUTH = frozenset(
    {S.HAND_TO_MOUTH, S.PILL_DISAPPEARED, S.DRINKING, S.SWALLOW_PHASE, S.VERIFIED}
)


# --------------------------------------------------------------------------- quan sát


@dataclass(frozen=True)
class FSMObservation:
    """Bằng chứng của một bước. Khoảng cách tính theo IOD; None = không quan sát được."""

    t: float
    pill_conf: float = 0.0
    pill_dist: float | None = None
    cup_conf: float = 0.0
    cup_dist: float | None = None
    container_conf: float = 0.0
    hand_mouth_dist: float | None = None
    action_probs: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.action_probs is not None and np.shape(self.action_probs) != (NUM_ACTIONS,):
            raise ValueError(f"action_probs phải có dạng ({NUM_ACTIONS},)")


def observation_from_vector(
    vector: np.ndarray, t: float, action_probs: np.ndarray | None = None
) -> FSMObservation:
    """Dựng quan sát từ vector khung (NUM_INPUT_DIMS,) theo FEATURE_SPEC.

    Khoảng cách tới miệng chỉ có nghĩa khi ``face_ok = 1`` (các đặc trưng đó bằng 0 khi mất mặt),
    nên trả None thay vì 0. Khoảng cách tay-miệng = nhỏ nhất của ngón trỏ, ngón cái, cổ tay (Hand)
    và cổ tay Pose (dự phòng khi Hand mất).
    """
    v = np.asarray(vector, dtype=np.float64)
    if v.shape != (NUM_INPUT_DIMS,):
        raise ValueError(f"vector phải có dạng ({NUM_INPUT_DIMS},)")
    yolo_ok, face_ok, hand_ok, pose_ok = (v[NUM_FEATURES + i] > 0.5 for i in range(4))

    def f(name: str) -> float:
        return float(v[FEATURE_INDEX[name]])

    pill_conf = f("pill_conf") if yolo_ok else 0.0
    cup_conf = f("cup_conf") if yolo_ok else 0.0
    container_conf = f("container_conf") if yolo_ok else 0.0
    pill_dist = f("pill_dist") if (face_ok and pill_conf > 0) else None
    cup_dist = f("cup_dist") if (face_ok and cup_conf > 0) else None
    dists: list[float] = []
    if face_ok and hand_ok:
        dists += [
            f("hand_index_mouth_dist"),
            f("hand_thumb_mouth_dist"),
            f("hand_wrist_mouth_dist"),
        ]
    if face_ok and pose_ok:
        dists.append(float(np.hypot(f("pose_wrist_dx"), f("pose_wrist_dy"))))
    return FSMObservation(
        t=float(t),
        pill_conf=pill_conf,
        pill_dist=pill_dist,
        cup_conf=cup_conf,
        cup_dist=cup_dist,
        container_conf=container_conf,
        hand_mouth_dist=min(dists) if dists else None,
        action_probs=None if action_probs is None else np.asarray(action_probs, dtype=np.float64),
    )


# --------------------------------------------------------------------------- kết quả


@dataclass(frozen=True)
class Transition:
    """Một lần chuyển trạng thái."""

    t: float
    src: FSMState
    dst: FSMState
    reason: str


@dataclass
class FSMResult:
    """Kết quả một phiên."""

    outcome: Outcome
    ended_by: str  # "mouth_check" | "timeout" | "end_of_clip"
    end_t: float
    final_state: FSMState
    transitions: list[Transition]
    timeouts: list[tuple[float, FSMState]]
    difficulty_flags: list[DifficultyFlag]
    order_flags: list[OrderFlag]
    num_sips: int
    num_mouth_approaches: int
    num_coughs: int
    verified_by_mouth_check: bool
    time_to_complete_sec: float | None
    reason: str  # lý do của kết luận (tiếng Việt, ngắn)
    states: list[FSMState] = field(default_factory=list)  # trạng thái sau mỗi bước

    @property
    def visited(self) -> list[FSMState]:
        """Chuỗi trạng thái đã đi qua (bắt đầu từ IDLE)."""
        return [S.IDLE, *(tr.dst for tr in self.transitions)]

    @property
    def sequence_valid(self) -> bool:
        """True nếu mọi cạnh hợp lệ và không có cờ thứ tự nào."""
        return not validate_sequence(self.visited) and not self.order_flags


def validate_sequence(states: list[FSMState]) -> list[str]:
    """Danh sách lỗi nếu chuỗi trạng thái có cạnh không thuộc ``ALLOWED_TRANSITIONS``."""
    errors = []
    if states and states[0] != S.IDLE:
        errors.append(f"chuỗi phải bắt đầu bằng IDLE, nhận {states[0].value}")
    for a, b in zip(states, states[1:], strict=False):
        if (a, b) not in ALLOWED_TRANSITIONS:
            errors.append(f"cạnh không hợp lệ {a.value} -> {b.value}")
    return errors


def state_onehot(state: FSMState) -> np.ndarray:
    """Mã one-hot của trạng thái (thứ tự theo ``FSMState``), dùng cho decision gate."""
    out = np.zeros(len(FSMState), dtype=np.float32)
    out[list(FSMState).index(state)] = 1.0
    return out


# --------------------------------------------------------------------------- máy trạng thái


class _Debounce:
    """Đếm số bước liên tiếp một điều kiện đúng."""

    def __init__(self) -> None:
        self.n = 0

    def update(self, cond: bool) -> int:
        self.n = self.n + 1 if cond else 0
        return self.n


class MedicationFSM:
    """FSM một phiên. Dùng: ``step(obs)`` cho từng khung rồi ``finalize()``."""

    def __init__(self, cfg: FSMConfig | AppConfig, difficulty: AppConfig | None = None) -> None:
        if isinstance(cfg, AppConfig):
            difficulty = cfg if difficulty is None else difficulty
            cfg = cfg.fsm
        self.cfg = cfg
        dcfg = difficulty.difficulty if difficulty is not None else None
        self._multiple_sips_min = dcfg.multiple_sips_min if dcfg else 3
        self._long_duration_sec = dcfg.long_duration_sec if dcfg else 30.0
        self._cough_min = dcfg.cough_min if dcfg else 1
        self._retry_min = dcfg.retry_min if dcfg else 1
        self.reset()

    # ------------------------------------------------------------------ trạng thái nội bộ

    def reset(self) -> None:
        """Về IDLE, xóa mọi bộ đếm."""
        self.state: FSMState = S.IDLE
        self.entered_t: float = 0.0
        self.last_t: float | None = None
        self.done = False
        self._result: FSMResult | None = None
        self._pill_present = False
        self._candidate: FSMState | None = None
        self._cand_n = 0
        self._swallow_seen = False
        self._cough_db = _Debounce()
        self._spit_db = _Debounce()
        self._check_db = _Debounce()
        self._drink_early_db = _Debounce()
        self._cough_counted = False
        self._spit_counted = False
        self.transitions: list[Transition] = []
        self.timeouts: list[tuple[float, FSMState]] = []
        self.order_flags: list[OrderFlag] = []
        self.states: list[FSMState] = []
        self.num_sips = 0
        self.num_mouth_approaches = 0
        self.num_coughs = 0
        self.spit_t: float | None = None
        self.last_mouth_t: float | None = None
        self.start_t: float | None = None  # lần đầu vào PILL_IN_HAND

    @property
    def result(self) -> FSMResult | None:
        """Kết quả khi phiên đã kết thúc (None nếu đang chạy)."""
        return self._result

    def _flag(self, f: OrderFlag) -> None:
        if f not in self.order_flags:
            self.order_flags.append(f)

    def _act(self, obs: FSMObservation, name: str) -> bool:
        if obs.action_probs is None:
            return False
        return bool(obs.action_probs[ACTION_INDEX[name]] >= self.cfg.thresholds.action_prob_min)

    # ------------------------------------------------------------------ bằng chứng

    def _evidence(self, obs: FSMObservation) -> dict[str, bool]:
        th = self.cfg.thresholds
        if obs.pill_conf >= th.pill_present_conf:
            self._pill_present = True
        elif obs.pill_conf < th.pill_absent_conf:
            self._pill_present = False
        pill = self._pill_present
        hand_near = obs.hand_mouth_dist is not None and obs.hand_mouth_dist <= th.near_mouth_dist
        # Vị trí viên thuốc (nếu đo được) được ưu tiên hơn vị trí tay: tay gần miệng mà viên thuốc
        # vẫn ở xa (gãi mặt, chỉnh kính) không được tính là đưa thuốc lên miệng.
        if obs.pill_dist is not None and obs.pill_conf > 0:
            to_mouth_geom = pill and obs.pill_dist <= th.near_mouth_dist
        else:
            to_mouth_geom = hand_near
        cup_at_mouth = (
            obs.cup_conf >= th.pill_present_conf
            and obs.cup_dist is not None
            and obs.cup_dist <= th.near_mouth_dist
        )
        return {
            "pill": pill,
            "pill_gone": not pill,
            "container": obs.container_conf >= th.pill_present_conf,
            "to_mouth": to_mouth_geom or self._act(obs, "pill_to_mouth"),
            "pill_strong": obs.pill_conf >= th.pill_present_conf,
            "drink": cup_at_mouth or self._act(obs, "drink_water"),
            "pick": self._act(obs, "pick_pill"),
            "swallow": self._act(obs, "swallow"),
            "spit": self._act(obs, "spit_out"),
            "check": self._act(obs, "open_mouth_check"),
        }

    def _propose(self, e: dict[str, bool]) -> tuple[FSMState | None, str]:
        """Trạng thái đích (chưa chống rung) và lý do; (None, "") nếu ở yên."""
        s = self.state
        if s == S.IDLE:
            if e["pill"] or e["container"] or e["pick"]:
                return S.PREPARING, "thấy thuốc/vỉ/lọ hoặc hành động lấy thuốc"
        elif s == S.PREPARING:
            if e["pill"]:
                return S.PILL_IN_HAND, "thấy viên thuốc"
        elif s == S.PILL_IN_HAND:
            if e["to_mouth"]:
                return S.HAND_TO_MOUTH, "tay/thuốc tới gần miệng"
            if e["pill_gone"]:
                return S.PREPARING, "thuốc không còn thấy, tay không ở miệng"
        elif s == S.HAND_TO_MOUTH:
            if e["pill_gone"]:
                return S.PILL_DISAPPEARED, "thuốc biến mất ở miệng"
            if not e["to_mouth"]:
                return S.PILL_IN_HAND, "rút tay khỏi miệng, thuốc vẫn thấy"
        elif s == S.PILL_DISAPPEARED:
            if e["drink"]:
                return S.DRINKING, "uống nước"
            if e["pill"]:
                return S.PILL_IN_HAND, "thuốc xuất hiện lại"
        elif s == S.DRINKING:
            if e["swallow"] or not e["drink"]:
                return S.SWALLOW_PHASE, "ngừng uống"
        elif s == S.SWALLOW_PHASE:
            if e["drink"]:
                return S.DRINKING, "thêm ngụm"
            if e["pill"] and e["to_mouth"] and not e["spit"]:
                return S.HAND_TO_MOUTH, "đưa thuốc lên miệng lần nữa"
            if (self._swallow_seen and not e["swallow"]) or e["check"]:
                return S.VERIFIED, "đã nuốt" if self._swallow_seen else "mở miệng kiểm tra"
        elif s == S.VERIFIED:
            if e["pill"] and e["to_mouth"] and not e["spit"]:
                return S.HAND_TO_MOUTH, "đưa thuốc lên miệng lần nữa"
            if e["drink"]:
                return S.DRINKING, "thêm ngụm sau khi nuốt"
        return None, ""

    # ------------------------------------------------------------------ chuyển trạng thái

    def _enter(self, dst: FSMState, t: float, reason: str) -> None:
        src = self.state
        if (src, dst) not in ALLOWED_TRANSITIONS:  # bảo vệ: không bao giờ xảy ra nếu bảng đúng
            raise AssertionError(f"cạnh không hợp lệ {src.value} -> {dst.value}")
        self.transitions.append(Transition(t, src, dst, reason))
        self.state = dst
        self.entered_t = t
        self._candidate, self._cand_n = None, 0
        if dst == S.PILL_IN_HAND and self.start_t is None:
            self.start_t = t
        if dst == S.HAND_TO_MOUTH:
            self.num_mouth_approaches += 1
            self.last_mouth_t = t
        if dst == S.PILL_IN_HAND and src == S.PILL_DISAPPEARED:
            self._flag(OrderFlag.PILL_REAPPEARED)
        if dst == S.DRINKING:
            self.num_sips += 1
        if dst == S.SWALLOW_PHASE:
            self._swallow_seen = False

    def _reason(self, outcome: Outcome, ended_by: str) -> str:
        """Lý do ngắn cho kết luận (dùng trong Event JSON và báo cáo)."""
        s = self.state
        how = {"timeout": "hết giờ", "end_of_clip": "hết clip", "mouth_check": "mở miệng kiểm tra"}
        if s in (S.IDLE, S.PREPARING):
            return f"không thấy cầm viên thuốc ({how[ended_by]} ở {s.value})"
        if s == S.PILL_IN_HAND:
            return f"cầm thuốc nhưng không đưa lên miệng ({how[ended_by]})"
        if s == S.HAND_TO_MOUTH:
            return f"thuốc lên miệng nhưng không thấy biến mất ({how[ended_by]})"
        if s == S.PILL_DISAPPEARED:
            return f"thuốc biến mất mà không thấy uống nước ({how[ended_by]})"
        if outcome == Outcome.SUSPECTED_NOT_SWALLOWED:
            return "thấy nhổ ra sau lần đưa thuốc lên miệng cuối cùng"
        base = "thuốc biến mất, đã uống nước"
        if ended_by == "mouth_check":
            return base + ", đã nuốt và mở miệng kiểm tra"
        if OrderFlag.SWALLOW_INFERRED in self.order_flags:
            return base + "; không thấy nuốt rõ (suy ra do hết giờ), không mở miệng kiểm tra"
        return base + f"; không mở miệng kiểm tra ({how[ended_by]} ở {s.value})"

    def _finish(self, outcome: Outcome, t: float, ended_by: str) -> FSMResult:
        verified = ended_by == "mouth_check"
        if self.state == S.PILL_DISAPPEARED:
            self._flag(OrderFlag.PILL_GONE_NO_DRINK)
        if self.state == S.HAND_TO_MOUTH:
            self._flag(OrderFlag.PILL_NOT_SEEN_GONE)
        if (
            outcome == Outcome.TAKEN
            and self.spit_t is not None
            and (self.last_mouth_t is None or self.spit_t >= self.last_mouth_t)
        ):
            outcome = Outcome.SUSPECTED_NOT_SWALLOWED  # nhổ sau lần đưa thuốc lên miệng cuối
        flags: list[DifficultyFlag] = []
        if self.num_sips >= self._multiple_sips_min:
            flags.append(DifficultyFlag.MULTIPLE_SIPS)
        duration = None if self.start_t is None else max(0.0, t - self.start_t)
        if duration is not None and duration > self._long_duration_sec:
            flags.append(DifficultyFlag.LONG_DURATION)
        if self.num_coughs >= self._cough_min:
            flags.append(DifficultyFlag.COUGH)
        if self.spit_t is not None:
            flags.append(DifficultyFlag.SPIT_OUT)
        if self.num_mouth_approaches >= 1 + self._retry_min:
            flags.append(DifficultyFlag.RETRY)
        self.done = True
        self._result = FSMResult(
            outcome=outcome,
            ended_by=ended_by,
            end_t=t,
            final_state=self.state,
            transitions=list(self.transitions),
            timeouts=list(self.timeouts),
            difficulty_flags=flags,
            order_flags=list(self.order_flags),
            num_sips=self.num_sips,
            num_mouth_approaches=self.num_mouth_approaches,
            num_coughs=self.num_coughs,
            verified_by_mouth_check=verified,
            time_to_complete_sec=duration,
            reason=self._reason(outcome, ended_by),
            states=list(self.states),
        )
        return self._result

    def _count_events(self, obs: FSMObservation, e: dict[str, bool]) -> None:
        """Ho và nhổ: đếm sườn lên sau khi giữ ``min_state_frames`` bước; chỉ hợp lệ sau miệng."""
        need = self.cfg.thresholds.min_state_frames
        for name, db in (("cough", self._cough_db), ("spit_out", self._spit_db)):
            n = db.update(self._act(obs, name))
            attr = "_cough_counted" if name == "cough" else "_spit_counted"
            if n == 0:
                setattr(self, attr, False)
            elif n >= need and not getattr(self, attr):
                setattr(self, attr, True)
                if self.state not in _AFTER_MOUTH:
                    self._flag(OrderFlag.EVENT_OUT_OF_ORDER)
                elif name == "cough":
                    self.num_coughs += 1
                else:
                    self.spit_t = obs.t
        # Uống nước khi viên thuốc vẫn thấy rõ (không tính độ trễ hysteresis lúc thuốc vừa mất).
        early = self.state in (S.PILL_IN_HAND, S.HAND_TO_MOUTH) and e["drink"] and e["pill_strong"]
        if self._drink_early_db.update(early) >= need:
            self._flag(OrderFlag.DRINK_BEFORE_PILL_GONE)

    def step(self, obs: FSMObservation) -> FSMState:
        """Xử lý một bước; trả về trạng thái sau bước. Bỏ qua nếu phiên đã kết thúc."""
        if self.done:
            return self.state
        if self.last_t is not None and obs.t < self.last_t:
            raise ValueError("thời gian quan sát phải không giảm")
        self.last_t = obs.t
        e = self._evidence(obs)
        self._count_events(obs, e)
        need = self.cfg.thresholds.min_state_frames

        # Mở miệng kiểm tra ở VERIFIED kết thúc phiên.
        n_check = self._check_db.update(e["check"])
        if self.state == S.VERIFIED and n_check >= need:
            self.states.append(self.state)
            self._finish(Outcome.TAKEN, obs.t, "mouth_check")
            return self.state
        if e["check"] and self.state in (S.PILL_DISAPPEARED, S.DRINKING) and n_check >= need:
            self._flag(OrderFlag.MOUTH_CHECK_BEFORE_SWALLOW)
        if self.state == S.SWALLOW_PHASE and e["swallow"]:
            self._swallow_seen = True

        # Timeout (IDLE do scheduler quản lý, không có timeout).
        if self.state != S.IDLE:
            limit = self.cfg.timeouts_sec[self.state]
            if obs.t - self.entered_t > limit:
                self.timeouts.append((obs.t, self.state))
                action = TIMEOUT_ACTIONS[self.state]
                if isinstance(action, Outcome):
                    self.states.append(self.state)
                    self._finish(action, obs.t, "timeout")
                    return self.state
                if self.state == S.SWALLOW_PHASE:
                    self._flag(OrderFlag.SWALLOW_INFERRED)
                self._enter(action, obs.t, f"hết giờ {self.state.value}")
                self.states.append(self.state)
                return self.state

        target, reason = self._propose(e)
        if target is not None and target == self._candidate:
            self._cand_n += 1
        else:
            self._candidate, self._cand_n = target, (1 if target is not None else 0)
        if target is not None and self._cand_n >= need:
            if target == S.VERIFIED and not self._swallow_seen and reason == "mở miệng kiểm tra":
                self._flag(OrderFlag.MOUTH_CHECK_BEFORE_SWALLOW)
            self._enter(target, obs.t, reason)
        self.states.append(self.state)
        return self.state

    def finalize(self, t: float | None = None) -> FSMResult:
        """Kết thúc phiên (hết clip) và trả kết quả; gọi lại thì trả kết quả cũ."""
        if self._result is not None:
            return self._result
        end_t = t if t is not None else (self.last_t if self.last_t is not None else 0.0)
        return self._finish(END_OF_CLIP_OUTCOME[self.state], end_t, "end_of_clip")


# --------------------------------------------------------------------------- tiện ích clip


def run_fsm_on_clip(
    features: np.ndarray,
    masks: np.ndarray,
    fps: float,
    cfg: AppConfig,
    action_probs: np.ndarray | None = None,
) -> FSMResult:
    """Chạy FSM trên cả clip (T khung). ``action_probs`` (T, NUM_ACTIONS) hoặc None."""
    n = features.shape[0]
    if action_probs is not None and action_probs.shape != (n, NUM_ACTIONS):
        raise ValueError(f"action_probs phải có dạng ({n}, {NUM_ACTIONS})")
    full = np.concatenate([features, masks.astype(np.float64)], axis=1)
    fsm = MedicationFSM(cfg)
    for i in range(n):
        obs = observation_from_vector(
            full[i], i / fps, None if action_probs is None else action_probs[i]
        )
        fsm.step(obs)
        if fsm.done:
            break
    return fsm.finalize((n - 1) / fps if n else 0.0)


def labels_to_onehot(labels: np.ndarray) -> np.ndarray:
    """Nhãn khung (T,) -> xác suất one-hot (T, NUM_ACTIONS) (dùng nhãn thật như TCN hoàn hảo)."""
    out = np.zeros((len(labels), NUM_ACTIONS), dtype=np.float64)
    out[np.arange(len(labels)), labels.astype(np.int64)] = 1.0
    return out
