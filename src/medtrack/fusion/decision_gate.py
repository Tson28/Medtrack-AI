"""Decision gate: hợp nhất TCN + FSM + mô hình phiên, quyết định gọi VLM, kết luận cuối.

Thuật toán (đặc tả mục 8):
    p_act  = xác suất hành động của TCN theo cửa sổ, gộp theo phiên (``pool_actions``)
    s_fsm  = kết luận FSM (TAKEN / MISSED / SUSPECTED_NOT_SWALLOWED)
    p_sess = xác suất khó nuốt của mô hình phiên (GBM)
    p_loc  = softmax(Wf · [one-hot(s_fsm), p_act_pooled, p_sess, 1])   (``StackingModel``)
    c = max(p_loc); margin = top1 - top2
    conflict = kết luận mà TCN ngụ ý (``implied_outcome``) khác kết luận FSM
    Gọi VLM nếu margin < tau_m, hoặc conflict, hoặc (thuốc biến mất và không thấy uống nước).
    p = lam · p_loc + (1 - lam) · p_vlm;  VLM xung đột mạnh với p_loc -> NEEDS_REVIEW.

Lớp của p_loc là 4 kết luận có nhãn thật (``GATE_OUTCOMES``); NEEDS_REVIEW không phải một lớp
mà là kết quả của gate khi bằng chứng mâu thuẫn.

Làm mượt + "giữ ≥ k cửa sổ liên tiếp" áp dụng lên CHUỖI xác suất hành động theo cửa sổ trước khi
gộp: một hành động chỉ được tính là có mặt nếu giữ đủ k cửa sổ liên tiếp (lọc rung một cửa sổ).

Hai pha để chạy thời gian thực không chặn: ``prepare`` (tính p_loc, điều kiện gọi VLM) rồi
``finalize`` (nhận kết quả VLM hoặc None). ``decide`` gộp cả hai cho chế độ đồng bộ.
Mọi kết luận là ƯỚC LƯỢNG xác suất.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from medtrack.config import AppConfig, SmoothingConfig, StackingConfig
from medtrack.fsm.state_machine import FSMResult, OrderFlag
from medtrack.schemas import (
    ACTION_INDEX,
    ACTION_LABELS,
    NUM_ACTIONS,
    DifficultyFlag,
    Outcome,
    VLMResult,
)

#: Các lớp của p_loc / p_vlm / p (thứ tự cố định).
GATE_OUTCOMES: tuple[Outcome, ...] = (
    Outcome.TAKEN,
    Outcome.MISSED,
    Outcome.SUSPECTED_NOT_SWALLOWED,
    Outcome.DIFFICULTY_SWALLOWING,
)
OUTCOME_POS: dict[Outcome, int] = {o: i for i, o in enumerate(GATE_OUTCOMES)}
N_OUT = len(GATE_OUTCOMES)

#: Tên các cột đầu vào stacking (không gồm bias).
STACK_FEATURE_NAMES: tuple[str, ...] = (
    *(f"fsm={o.value}" for o in GATE_OUTCOMES),
    *(f"act={a}" for a in ACTION_LABELS),
    "p_sess",
)
N_STACK = len(STACK_FEATURE_NAMES)


# --------------------------------------------------------------------------- làm mượt + gộp


def median_filter(x: np.ndarray, size: int) -> np.ndarray:
    """Lọc trung vị theo trục 0 (biên: lặp giá trị đầu/cuối). ``size`` chẵn được làm tròn lẻ."""
    x = np.asarray(x, dtype=np.float64)
    if size <= 1 or len(x) == 0:
        return x.copy()
    half = size // 2
    pad = np.concatenate([np.repeat(x[:1], half, 0), x, np.repeat(x[-1:], half, 0)], axis=0)
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * half + 1, axis=0)
    return np.median(win, axis=-1)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True))


def pool_actions(
    window_probs: np.ndarray | None, sm: SmoothingConfig, k: int | None = None
) -> np.ndarray:
    """Gộp xác suất hành động theo phiên (NUM_ACTIONS,): mức có mặt của từng hành động.

    - ``median``: lọc trung vị theo thời gian, rồi lấy max theo phiên của min trượt trên k cửa
      sổ liên tiếp (= mức xác suất mà hành động GIỮ được ít nhất k cửa sổ).
    - ``hysteresis``: hành động "bật" khi p >= high, giữ tới khi p < low; điểm = trung bình p của
      đoạn bật dài nhất có ít nhất k cửa sổ (0 nếu không có đoạn nào đủ dài).
    Phiên ngắn hơn k cửa sổ: dùng toàn bộ các cửa sổ có (k thu về số cửa sổ).
    """
    k = sm.k_consecutive if k is None else k
    if window_probs is None or len(window_probs) == 0:
        return np.zeros(NUM_ACTIONS)
    p = np.asarray(window_probs, dtype=np.float64)
    kk = max(1, min(k, len(p)))
    if sm.method == "median":
        s = median_filter(p, sm.median_window)
        mins = np.lib.stride_tricks.sliding_window_view(s, kk, axis=0).min(axis=-1)
        return mins.max(axis=0)
    out = np.zeros(NUM_ACTIONS)
    for c in range(NUM_ACTIONS):
        on = np.zeros(len(p), dtype=bool)
        state = False
        for i, v in enumerate(p[:, c]):
            state = v >= sm.hysteresis_high if not state else v >= sm.hysteresis_low
            on[i] = state
        best = 0.0
        for a, b in _runs(on):
            if b - a >= kk:
                best = max(best, float(p[a:b, c].mean()))
        out[c] = best
    return out


def implied_outcome(pooled: np.ndarray, thr: float) -> Outcome:
    """Kết luận mà riêng chuỗi hành động TCN ngụ ý (để phát hiện xung đột với FSM).

    nhổ thuốc -> SUSPECTED; không đưa thuốc lên miệng -> MISSED; đưa lên miệng nhưng không uống
    nước -> SUSPECTED; còn lại -> TAKEN.
    """
    has = {a: pooled[ACTION_INDEX[a]] >= thr for a in ("spit_out", "pill_to_mouth", "drink_water")}
    if has["spit_out"]:
        return Outcome.SUSPECTED_NOT_SWALLOWED
    if not has["pill_to_mouth"]:
        return Outcome.MISSED
    if not has["drink_water"]:
        return Outcome.SUSPECTED_NOT_SWALLOWED
    return Outcome.TAKEN


# --------------------------------------------------------------------------- stacking


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


@dataclass
class StackingModel:
    """Hồi quy softmax đa lớp p_loc = softmax(W · [x, 1]); W có dạng (N_OUT, N_STACK + 1)."""

    W: np.ndarray
    fitted: bool = False

    @classmethod
    def prior(cls) -> StackingModel:
        """Trọng số khởi tạo (CHƯA huấn luyện) để chạy được khi chưa có fit_fusion.

        Tin kết luận FSM; p_sess cao đẩy sang DIFFICULTY_SWALLOWING khi FSM nói TAKEN.
        """
        w = np.zeros((N_OUT, N_STACK + 1))
        for o in (Outcome.TAKEN, Outcome.MISSED, Outcome.SUSPECTED_NOT_SWALLOWED):
            w[OUTCOME_POS[o], OUTCOME_POS[o]] = 3.0
        d = OUTCOME_POS[Outcome.DIFFICULTY_SWALLOWING]
        w[d, STACK_FEATURE_NAMES.index("p_sess")] = 4.5
        w[d, -1] = -1.0
        for o in (Outcome.MISSED, Outcome.SUSPECTED_NOT_SWALLOWED):
            w[d, OUTCOME_POS[o]] = -3.0
        return cls(W=w, fitted=False)

    @classmethod
    def fit(
        cls, x: np.ndarray, y: np.ndarray, cfg: StackingConfig, balanced: bool = True
    ) -> StackingModel:
        """Adam toàn lô trên CE có trọng số lớp cân bằng + L2 (``l2 / N``, không phạt bias)."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        if x.ndim != 2 or x.shape[1] != N_STACK:
            raise ValueError(f"x phải có dạng (N, {N_STACK})")
        if len(np.unique(y)) < 2:
            raise ValueError("Cần ít nhất hai lớp để huấn luyện stacking")
        xb = np.hstack([x, np.ones((len(x), 1))])
        onehot = np.eye(N_OUT)[y]
        counts = np.bincount(y, minlength=N_OUT).astype(np.float64)
        sw = (len(y) / (np.count_nonzero(counts) * counts[y])) if balanced else np.ones(len(y))
        sw = sw / sw.sum()
        w = np.zeros((N_OUT, N_STACK + 1))
        reg = np.ones_like(w)
        reg[:, -1] = 0.0
        m = np.zeros_like(w)
        v = np.zeros_like(w)
        b1, b2, eps = 0.9, 0.999, 1e-8
        for t in range(1, cfg.max_iter + 1):
            p = softmax(xb @ w.T)
            grad = ((p - onehot) * sw[:, None]).T @ xb + cfg.l2 * reg * w / len(y)
            m = b1 * m + (1 - b1) * grad
            v = b2 * v + (1 - b2) * grad**2
            w -= cfg.lr * (m / (1 - b1**t)) / (np.sqrt(v / (1 - b2**t)) + eps)
        return cls(W=w, fitted=True)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        return softmax(np.hstack([x, np.ones((len(x), 1))]) @ self.W.T)

    def to_dict(self) -> dict[str, Any]:
        return {
            "W": self.W.tolist(),
            "fitted": self.fitted,
            "features": [*STACK_FEATURE_NAMES, "bias"],
            "outcomes": [o.value for o in GATE_OUTCOMES],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> StackingModel:
        if d.get("features") != [*STACK_FEATURE_NAMES, "bias"]:
            raise ValueError("Cột stacking trong tệp không khớp mã hiện tại")
        if d.get("outcomes") != [o.value for o in GATE_OUTCOMES]:
            raise ValueError("Danh sách kết luận trong tệp không khớp mã hiện tại")
        return cls(W=np.asarray(d["W"], dtype=np.float64), fitted=bool(d.get("fitted", True)))


# --------------------------------------------------------------------------- VLM -> phân phối


#: Cờ VLM được coi là dấu hiệu khó nuốt (nhổ thuộc SUSPECTED, không tính ở đây).
_VLM_DIFFICULTY = frozenset(DifficultyFlag) - {DifficultyFlag.SPIT_OUT}


def vlm_to_distribution(res: VLMResult) -> np.ndarray:
    """Phân phối (N_OUT,) từ kết quả VLM: ``confidence`` cho lớp ánh xạ, phần còn lại chia đều."""
    signs = set(res.difficulty_signs)
    if DifficultyFlag.SPIT_OUT in signs:
        o = Outcome.SUSPECTED_NOT_SWALLOWED
    elif not res.pill_taken:
        o = Outcome.MISSED
    elif not res.water_drunk:
        o = Outcome.SUSPECTED_NOT_SWALLOWED
    elif signs & _VLM_DIFFICULTY:
        o = Outcome.DIFFICULTY_SWALLOWING
    else:
        o = Outcome.TAKEN
    p = np.full(N_OUT, (1.0 - res.confidence) / (N_OUT - 1))
    p[OUTCOME_POS[o]] = res.confidence
    return p


# --------------------------------------------------------------------------- gate


@dataclass(frozen=True)
class GateParams:
    """Tham số chọn trên validation (fit_fusion); mặc định lấy từ fusion.yaml."""

    tau_m: float
    lam: float
    k_consecutive: int

    @classmethod
    def from_config(cls, cfg: AppConfig) -> GateParams:
        f = cfg.fusion
        return cls(f.tau_m, f.lam, f.smoothing.k_consecutive)


@dataclass
class GateInputs:
    """Bằng chứng của một phiên."""

    fsm: FSMResult
    window_probs: np.ndarray | None  # (W, NUM_ACTIONS) hoặc None khi không có TCN
    p_sess: float
    session_flags: list[DifficultyFlag] = field(default_factory=list)


@dataclass
class GatePrepared:
    """Kết quả pha 1: p_loc và quyết định có gọi VLM không."""

    inputs: GateInputs
    x: np.ndarray
    p_loc: np.ndarray
    pooled: np.ndarray | None
    implied: Outcome | None
    conflict: bool
    margin: float
    triggers: list[str]

    @property
    def wants_vlm(self) -> bool:
        return bool(self.triggers)


@dataclass
class GateDecision:
    """Kết luận cuối của một phiên."""

    outcome: Outcome
    probabilities: dict[Outcome, float]
    p_loc: np.ndarray
    p_vlm: np.ndarray | None
    margin: float
    confidence: float
    conflict: bool
    implied_outcome: Outcome | None
    triggers: list[str]
    used_vlm: bool
    vlm_result: VLMResult | None
    needs_review: bool
    difficulty_flags: list[DifficultyFlag]
    reason: str


def merge_flags(*groups: list[DifficultyFlag]) -> list[DifficultyFlag]:
    """Hợp các nhóm cờ, bỏ trùng, theo thứ tự của ``DifficultyFlag``."""
    have = {f for g in groups for f in g}
    return [f for f in DifficultyFlag if f in have]


class DecisionGate:
    """Decision gate theo đặc tả; ``stacking`` None -> trọng số khởi tạo (chưa huấn luyện)."""

    def __init__(
        self,
        cfg: AppConfig,
        stacking: StackingModel | None = None,
        params: GateParams | None = None,
    ) -> None:
        self.cfg = cfg
        self.stacking = stacking or StackingModel.prior()
        self.params = params or GateParams.from_config(cfg)

    def features(self, inp: GateInputs) -> tuple[np.ndarray, np.ndarray | None]:
        """Vector stacking (N_STACK,) và p_act đã gộp (None nếu không có TCN)."""
        fsm_onehot = np.zeros(N_OUT)
        fsm_onehot[OUTCOME_POS[inp.fsm.outcome]] = 1.0
        pooled = (
            None
            if inp.window_probs is None
            else pool_actions(
                inp.window_probs, self.cfg.fusion.smoothing, self.params.k_consecutive
            )
        )
        act = np.zeros(NUM_ACTIONS) if pooled is None else pooled
        return np.concatenate([fsm_onehot, act, [float(inp.p_sess)]]), pooled

    def prepare(self, inp: GateInputs) -> GatePrepared:
        """Pha 1: p_loc, margin, conflict và các lý do gọi VLM."""
        if inp.fsm.outcome not in OUTCOME_POS:
            raise ValueError(f"Kết luận FSM không hợp lệ cho gate: {inp.fsm.outcome}")
        x, pooled = self.features(inp)
        p_loc = self.stacking.predict_proba(x)[0]
        top = np.sort(p_loc)[::-1]
        margin = float(top[0] - top[1])
        implied = (
            None if pooled is None else implied_outcome(pooled, self.cfg.fusion.action_presence_thr)
        )
        conflict = implied is not None and implied != inp.fsm.outcome
        tr = self.cfg.fusion.vlm_trigger
        triggers = []
        if tr.on_low_margin and margin < self.params.tau_m:
            triggers.append("low_margin")
        if tr.on_conflict and conflict:
            triggers.append("conflict")
        if tr.on_pill_vanish_no_water and OrderFlag.PILL_GONE_NO_DRINK in inp.fsm.order_flags:
            triggers.append("pill_vanish_no_water")
        return GatePrepared(inp, x, p_loc, pooled, implied, conflict, margin, triggers)

    def finalize(self, prep: GatePrepared, vlm: VLMResult | None) -> GateDecision:
        """Pha 2: trộn với VLM (nếu có), kiểm tra xung đột mạnh, gộp cờ, lý do."""
        p_loc = prep.p_loc
        p_vlm = None if vlm is None else vlm_to_distribution(vlm)
        needs_review = False
        if p_vlm is None:
            p = p_loc
        else:
            lam = self.params.lam
            p = lam * p_loc + (1.0 - lam) * p_vlm
            l1 = float(np.abs(p_loc - p_vlm).sum())
            needs_review = (
                int(np.argmax(p_vlm)) != int(np.argmax(p_loc))
                and l1 >= self.cfg.fusion.vlm_strong_conflict_l1
            )
        p = p / p.sum()
        outcome = Outcome.NEEDS_REVIEW if needs_review else GATE_OUTCOMES[int(np.argmax(p))]
        flags = merge_flags(
            prep.inputs.fsm.difficulty_flags,
            prep.inputs.session_flags,
            list(vlm.difficulty_signs) if vlm is not None else [],
        )
        parts = [f"FSM: {prep.inputs.fsm.reason}", f"p_sess={prep.inputs.p_sess:.2f}"]
        if prep.conflict:
            parts.append(f"TCN ngụ ý {prep.implied.value} khác FSM")  # type: ignore[union-attr]
        if prep.triggers:
            parts.append("gọi VLM vì " + ", ".join(prep.triggers))
            parts.append("VLM: " + (vlm.reason if vlm is not None else "không có kết quả"))
        if needs_review:
            parts.append("VLM xung đột mạnh với p_loc -> cần người xem xét")
        return GateDecision(
            outcome=outcome,
            probabilities={o: float(v) for o, v in zip(GATE_OUTCOMES, p, strict=True)},
            p_loc=p_loc,
            p_vlm=p_vlm,
            margin=prep.margin,
            confidence=float(p.max()),
            conflict=prep.conflict,
            implied_outcome=prep.implied,
            triggers=prep.triggers,
            used_vlm=vlm is not None,
            vlm_result=vlm,
            needs_review=needs_review,
            difficulty_flags=flags,
            reason="; ".join(parts),
        )

    def decide(
        self, inp: GateInputs, vlm_fn: Callable[[GatePrepared], VLMResult | None] | None = None
    ) -> GateDecision:
        """Đồng bộ: prepare -> (gọi ``vlm_fn`` nếu có lý do và VLM được bật) -> finalize."""
        prep = self.prepare(inp)
        vlm = vlm_fn(prep) if (vlm_fn is not None and prep.wants_vlm) else None
        return self.finalize(prep, vlm)
