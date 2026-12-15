"""FSM: mọi nhánh chuyển trạng thái, mọi timeout, kết luận khi hết clip, cờ thứ tự."""

from __future__ import annotations

import numpy as np
import pytest

from medtrack.config import AppConfig
from medtrack.data.annotations import load_clip_npz, read_sessions_json
from medtrack.features.spec import FEATURE_INDEX, NUM_FEATURES, NUM_INPUT_DIMS
from medtrack.fsm.state_machine import (
    ALLOWED_TRANSITIONS,
    END_OF_CLIP_OUTCOME,
    TIMEOUT_ACTIONS,
    FSMObservation,
    MedicationFSM,
    OrderFlag,
    labels_to_onehot,
    observation_from_vector,
    run_fsm_on_clip,
    state_onehot,
    validate_sequence,
)
from medtrack.schemas import ACTION_INDEX, NUM_ACTIONS, DifficultyFlag, FSMState, Outcome

S = FSMState
DT = 0.05


def act(name: str | None) -> np.ndarray | None:
    if name is None:
        return None
    p = np.zeros(NUM_ACTIONS)
    p[ACTION_INDEX[name]] = 1.0
    return p


class Driver:
    """Bơm quan sát vào FSM với bước thời gian cố định."""

    def __init__(self, cfg: AppConfig) -> None:
        self.fsm = MedicationFSM(cfg)
        self.t = 0.0

    def step(self, n: int = 1, dt: float = DT, a: str | None = None, **kw) -> FSMState:
        for _ in range(n):
            self.fsm.step(FSMObservation(t=self.t, action_probs=act(a), **kw))
            self.t += dt
        return self.fsm.state

    def until(self, target: FSMState, max_steps: int = 20, **kw) -> int:
        """Bước cho tới khi vào ``target``; trả về số bước đã dùng."""
        for i in range(1, max_steps + 1):
            if self.step(**kw) == target:
                return i
        raise AssertionError(f"không tới {target}, đang ở {self.fsm.state}")


# Quan sát "giữ nguyên" cho từng trạng thái (không kích hoạt chuyển nào khác).
HOLD = {
    S.PREPARING: dict(container_conf=0.9),
    S.PILL_IN_HAND: dict(pill_conf=0.9, pill_dist=2.0),
    S.HAND_TO_MOUTH: dict(pill_conf=0.9, pill_dist=0.3),
    S.PILL_DISAPPEARED: dict(hand_mouth_dist=0.3),
    S.DRINKING: dict(cup_conf=0.9, cup_dist=0.3),
    S.SWALLOW_PHASE: dict(cup_conf=0.9, cup_dist=2.0),
    S.VERIFIED: dict(),
}


def goto(d: Driver, target: FSMState) -> None:
    """Đi theo chuỗi chính tới ``target`` chỉ bằng bằng chứng hình học (+ hành động nuốt)."""
    order = [
        S.PREPARING,
        S.PILL_IN_HAND,
        S.HAND_TO_MOUTH,
        S.PILL_DISAPPEARED,
        S.DRINKING,
        S.SWALLOW_PHASE,
        S.VERIFIED,
    ]
    for s in order:
        if s == S.VERIFIED:
            d.step(3, a="swallow")
            d.until(S.VERIFIED, a="idle")
        else:
            d.until(s, **HOLD[s])
        if s == target:
            return


@pytest.fixture()
def d(cfg: AppConfig) -> Driver:
    return Driver(cfg)


# --------------------------------------------------------------------------- cấu trúc


def test_timeout_table_covers_every_non_idle_state(cfg: AppConfig) -> None:
    assert set(TIMEOUT_ACTIONS) == set(cfg.fsm.timeouts_sec) == set(FSMState) - {S.IDLE}
    assert set(END_OF_CLIP_OUTCOME) == set(FSMState)
    for src, action in TIMEOUT_ACTIONS.items():
        if isinstance(action, FSMState):
            assert (src, action) in ALLOWED_TRANSITIONS


def test_fsm_outcomes_are_the_three_in_spec() -> None:
    """Đặc tả: FSM chỉ kết luận TAKEN / MISSED / SUSPECTED_NOT_SWALLOWED."""
    outs = set(END_OF_CLIP_OUTCOME.values()) | {
        a for a in TIMEOUT_ACTIONS.values() if isinstance(a, Outcome)
    }
    assert outs == {Outcome.TAKEN, Outcome.MISSED, Outcome.SUSPECTED_NOT_SWALLOWED}


def test_validate_sequence() -> None:
    assert validate_sequence([S.IDLE, S.PREPARING, S.PILL_IN_HAND]) == []
    errs = validate_sequence([S.IDLE, S.DRINKING])
    assert errs and "IDLE -> DRINKING" in errs[0]
    assert validate_sequence([S.PREPARING])


def test_state_onehot() -> None:
    v = state_onehot(S.DRINKING)
    assert v.sum() == 1 and v[list(FSMState).index(S.DRINKING)] == 1


# --------------------------------------------------------------------------- chuỗi chính


def test_happy_path_ends_with_mouth_check(d: Driver) -> None:
    goto(d, S.VERIFIED)
    d.until(S.VERIFIED, a="open_mouth_check", max_steps=1)  # vẫn VERIFIED ở bước đầu
    d.step(3, a="open_mouth_check")
    r = d.fsm.result
    assert r is not None and d.fsm.done
    assert r.outcome == Outcome.TAKEN and r.ended_by == "mouth_check"
    assert r.verified_by_mouth_check
    assert r.visited == [
        S.IDLE, S.PREPARING, S.PILL_IN_HAND, S.HAND_TO_MOUTH,
        S.PILL_DISAPPEARED, S.DRINKING, S.SWALLOW_PHASE, S.VERIFIED,
    ]  # fmt: skip
    assert r.num_sips == 1 and r.num_mouth_approaches == 1
    assert r.difficulty_flags == [] and r.order_flags == []
    assert r.sequence_valid
    assert "mở miệng kiểm tra" in r.reason
    assert r.time_to_complete_sec is not None and r.time_to_complete_sec > 0


def test_debounce_needs_min_state_frames(d: Driver, cfg: AppConfig) -> None:
    need = cfg.fsm.thresholds.min_state_frames
    d.step(need - 1, container_conf=0.9)
    assert d.fsm.state == S.IDLE
    d.step(1, container_conf=0.9)
    assert d.fsm.state == S.PREPARING


def test_debounce_resets_on_interruption(d: Driver, cfg: AppConfig) -> None:
    need = cfg.fsm.thresholds.min_state_frames
    d.step(need - 1, container_conf=0.9)
    d.step(1)  # gián đoạn
    d.step(need - 1, container_conf=0.9)
    assert d.fsm.state == S.IDLE


@pytest.mark.parametrize(
    "kw",
    [dict(pill_conf=0.9), dict(container_conf=0.9), dict(a="pick_pill")],
    ids=["pill", "container", "pick_action"],
)
def test_idle_to_preparing_triggers(d: Driver, kw: dict) -> None:
    d.until(S.PREPARING, **kw)


def test_idle_stays_without_evidence(d: Driver) -> None:
    d.step(2000, dt=1.0, cup_conf=0.9, cup_dist=3.0)  # IDLE không có timeout
    assert d.fsm.state == S.IDLE and not d.fsm.done


def test_pill_hysteresis(d: Driver, cfg: AppConfig) -> None:
    th = cfg.fsm.thresholds
    goto(d, S.HAND_TO_MOUTH)
    mid = (th.pill_absent_conf + th.pill_present_conf) / 2
    d.step(10, pill_conf=mid, pill_dist=0.3)  # vùng giữa: vẫn coi là "thấy"
    assert d.fsm.state == S.HAND_TO_MOUTH
    d.until(S.PILL_DISAPPEARED, pill_conf=th.pill_absent_conf - 0.01, hand_mouth_dist=0.3)


def test_pill_in_hand_back_to_preparing(d: Driver) -> None:
    goto(d, S.PILL_IN_HAND)
    d.until(S.PREPARING, container_conf=0.9)


@pytest.mark.parametrize(
    "kw",
    [
        dict(pill_conf=0.9, pill_dist=0.3),
        dict(pill_conf=0.9, a="pill_to_mouth", pill_dist=2.0),
        dict(pill_conf=0.9, hand_mouth_dist=0.3),  # pill_dist không đo được -> dùng tay
    ],
    ids=["pill_near", "action", "hand_near_no_pill_pos"],
)
def test_pill_in_hand_to_mouth_triggers(d: Driver, kw: dict) -> None:
    goto(d, S.PILL_IN_HAND)
    d.until(S.HAND_TO_MOUTH, **kw)


def test_hand_near_but_pill_far_is_not_to_mouth(d: Driver) -> None:
    goto(d, S.PILL_IN_HAND)
    d.step(20, pill_conf=0.9, pill_dist=2.0, hand_mouth_dist=0.2)
    assert d.fsm.state == S.PILL_IN_HAND


def test_hand_to_mouth_withdraw(d: Driver) -> None:
    goto(d, S.HAND_TO_MOUTH)
    d.until(S.PILL_IN_HAND, pill_conf=0.9, pill_dist=2.0)


def test_pill_reappears_after_disappearing(d: Driver) -> None:
    goto(d, S.PILL_DISAPPEARED)
    d.until(S.PILL_IN_HAND, pill_conf=0.9, pill_dist=2.0)
    assert OrderFlag.PILL_REAPPEARED in d.fsm.order_flags


@pytest.mark.parametrize(
    "kw", [dict(cup_conf=0.9, cup_dist=0.3), dict(a="drink_water")], ids=["cup", "action"]
)
def test_disappeared_to_drinking_triggers(d: Driver, kw: dict) -> None:
    goto(d, S.PILL_DISAPPEARED)
    d.until(S.DRINKING, **kw)


def test_cup_far_is_not_drinking(d: Driver) -> None:
    goto(d, S.PILL_DISAPPEARED)
    d.step(20, cup_conf=0.9, cup_dist=1.5)
    assert d.fsm.state == S.PILL_DISAPPEARED


@pytest.mark.parametrize(
    "kw", [dict(cup_conf=0.9, cup_dist=2.0), dict(a="swallow")], ids=["cup_away", "swallow"]
)
def test_drinking_to_swallow_triggers(d: Driver, kw: dict) -> None:
    goto(d, S.DRINKING)
    d.until(S.SWALLOW_PHASE, **kw)


def test_extra_sip_from_swallow_phase(d: Driver) -> None:
    goto(d, S.SWALLOW_PHASE)
    d.until(S.DRINKING, cup_conf=0.9, cup_dist=0.3)
    d.until(S.SWALLOW_PHASE, cup_conf=0.9, cup_dist=2.0)
    d.until(S.DRINKING, a="drink_water")
    r = d.fsm.finalize()
    assert r.num_sips == 3
    assert DifficultyFlag.MULTIPLE_SIPS in r.difficulty_flags  # multiple_sips_min = 3


def test_swallow_phase_to_verified_needs_swallow_to_end(d: Driver) -> None:
    goto(d, S.SWALLOW_PHASE)
    d.step(10, a="swallow")
    assert d.fsm.state == S.SWALLOW_PHASE  # đang nuốt
    d.until(S.VERIFIED, a="idle")
    assert d.fsm.order_flags == []


def test_mouth_check_without_swallow_flags_order(d: Driver) -> None:
    goto(d, S.SWALLOW_PHASE)
    d.until(S.VERIFIED, a="open_mouth_check")
    assert OrderFlag.MOUTH_CHECK_BEFORE_SWALLOW in d.fsm.order_flags
    d.step(3, a="open_mouth_check")
    assert d.fsm.result is not None and d.fsm.result.outcome == Outcome.TAKEN


def test_mouth_check_while_drinking_flags_order(d: Driver) -> None:
    goto(d, S.DRINKING)
    d.step(3, a="open_mouth_check")
    assert OrderFlag.MOUTH_CHECK_BEFORE_SWALLOW in d.fsm.order_flags


def test_extra_sip_after_verified(d: Driver) -> None:
    goto(d, S.VERIFIED)
    d.until(S.DRINKING, cup_conf=0.9, cup_dist=0.3)
    assert d.fsm.num_sips == 2


@pytest.mark.parametrize("src", [S.SWALLOW_PHASE, S.VERIFIED])
def test_retry_from_late_states(d: Driver, src: FSMState) -> None:
    goto(d, src)
    d.until(S.HAND_TO_MOUTH, pill_conf=0.9, pill_dist=0.3)
    r = d.fsm.finalize()
    assert r.num_mouth_approaches == 2
    assert DifficultyFlag.RETRY in r.difficulty_flags


def test_spit_is_not_retry(d: Driver) -> None:
    goto(d, S.SWALLOW_PHASE)
    d.step(10, pill_conf=0.9, pill_dist=0.3, a="spit_out")
    assert d.fsm.state == S.SWALLOW_PHASE
    r = d.fsm.finalize()
    assert DifficultyFlag.SPIT_OUT in r.difficulty_flags
    assert r.outcome == Outcome.SUSPECTED_NOT_SWALLOWED  # nhổ sau lần đưa lên miệng cuối


def test_spit_then_retry_can_still_be_taken(d: Driver) -> None:
    goto(d, S.DRINKING)
    d.step(5, a="spit_out", cup_conf=0.9, cup_dist=0.3)
    d.until(S.SWALLOW_PHASE, cup_conf=0.9, cup_dist=2.0)
    d.until(S.HAND_TO_MOUTH, pill_conf=0.9, pill_dist=0.3)  # thử lại sau khi nhổ
    d.until(S.PILL_DISAPPEARED, hand_mouth_dist=0.3)
    d.until(S.DRINKING, cup_conf=0.9, cup_dist=0.3)
    r = d.fsm.finalize()
    assert r.outcome == Outcome.TAKEN
    assert {DifficultyFlag.SPIT_OUT, DifficultyFlag.RETRY} <= set(r.difficulty_flags)


# --------------------------------------------------------------------------- timeout


@pytest.mark.parametrize("state", [s for s in FSMState if s != S.IDLE], ids=lambda s: s.value)
def test_every_timeout(cfg: AppConfig, state: FSMState) -> None:
    d = Driver(cfg)
    goto(d, state)
    assert d.fsm.state == state
    limit = cfg.fsm.timeouts_sec[state]
    entered = d.fsm.entered_t
    dt = 0.25
    # Ngay trước giới hạn: chưa hết giờ.
    while d.t - entered <= limit:
        d.step(dt=dt, **HOLD[state])
    assert d.fsm.state == state and not d.fsm.done and d.fsm.timeouts == []
    d.step(dt=dt, **HOLD[state])  # vượt giới hạn
    assert d.fsm.timeouts and d.fsm.timeouts[-1][1] == state
    action = TIMEOUT_ACTIONS[state]
    if isinstance(action, Outcome):
        r = d.fsm.result
        assert r is not None and r.outcome == action and r.ended_by == "timeout"
        assert r.final_state == state and not r.verified_by_mouth_check
    else:
        assert d.fsm.state == action and not d.fsm.done
        assert d.fsm.transitions[-1].reason.startswith("hết giờ")
        if state == S.SWALLOW_PHASE:
            assert OrderFlag.SWALLOW_INFERRED in d.fsm.order_flags


def test_timeout_clock_restarts_on_each_state(d: Driver, cfg: AppConfig) -> None:
    goto(d, S.HAND_TO_MOUTH)
    lim = cfg.fsm.timeouts_sec[S.HAND_TO_MOUTH]
    d.step(int((lim - 1) / DT), pill_conf=0.9, pill_dist=0.3)
    d.until(S.PILL_IN_HAND, pill_conf=0.9, pill_dist=2.0)
    d.until(S.HAND_TO_MOUTH, pill_conf=0.9, pill_dist=0.3)
    d.step(int((lim - 1) / DT), pill_conf=0.9, pill_dist=0.3)
    assert not d.fsm.done


# --------------------------------------------------------------------------- hết clip


@pytest.mark.parametrize("state", list(FSMState), ids=lambda s: s.value)
def test_end_of_clip_outcome_per_state(cfg: AppConfig, state: FSMState) -> None:
    d = Driver(cfg)
    if state != S.IDLE:
        goto(d, state)
    r = d.fsm.finalize()
    assert r.outcome == END_OF_CLIP_OUTCOME[state] and r.ended_by == "end_of_clip"
    assert r.final_state == state
    assert d.fsm.finalize() is r  # gọi lại trả kết quả cũ


def test_steps_after_done_are_ignored(d: Driver) -> None:
    goto(d, S.PREPARING)
    d.step(dt=100.0, container_conf=0.9)
    d.step(dt=100.0, container_conf=0.9)
    assert d.fsm.done
    n = len(d.fsm.transitions)
    d.step(10, pill_conf=0.9)
    assert len(d.fsm.transitions) == n and d.fsm.result.outcome == Outcome.MISSED


def test_time_must_not_decrease(cfg: AppConfig) -> None:
    fsm = MedicationFSM(cfg)
    fsm.step(FSMObservation(t=1.0))
    with pytest.raises(ValueError):
        fsm.step(FSMObservation(t=0.5))


def test_reset(d: Driver) -> None:
    goto(d, S.DRINKING)
    d.fsm.reset()
    assert d.fsm.state == S.IDLE and d.fsm.transitions == [] and d.fsm.num_sips == 0


# --------------------------------------------------------------------------- cờ thứ tự


def test_drink_before_pill_gone(d: Driver) -> None:
    goto(d, S.HAND_TO_MOUTH)
    d.step(5, pill_conf=0.9, pill_dist=0.3, a="drink_water")
    assert OrderFlag.DRINK_BEFORE_PILL_GONE in d.fsm.order_flags
    assert not d.fsm.finalize().sequence_valid


def test_drink_flag_ignores_hysteresis_lag(d: Driver, cfg: AppConfig) -> None:
    """Thuốc vừa mờ dần (vùng hysteresis) khi bắt đầu uống: không phải sai thứ tự."""
    goto(d, S.HAND_TO_MOUTH)
    d.step(5, pill_conf=0.3, pill_dist=0.3, a="drink_water")
    assert OrderFlag.DRINK_BEFORE_PILL_GONE not in d.fsm.order_flags


@pytest.mark.parametrize("event", ["cough", "spit_out"])
def test_event_before_mouth_is_out_of_order_not_flag(d: Driver, event: str) -> None:
    goto(d, S.PILL_IN_HAND)
    d.step(5, a=event, pill_conf=0.9, pill_dist=2.0)
    r = d.fsm.finalize()
    assert OrderFlag.EVENT_OUT_OF_ORDER in r.order_flags
    assert DifficultyFlag.COUGH not in r.difficulty_flags
    assert DifficultyFlag.SPIT_OUT not in r.difficulty_flags


def test_cough_counted_once_per_episode(d: Driver, cfg: AppConfig) -> None:
    need = cfg.fsm.thresholds.min_state_frames
    goto(d, S.DRINKING)
    hold = HOLD[S.DRINKING]
    d.step(need - 1, a="cough", **hold)  # quá ngắn: không tính
    d.step(1, **hold)
    assert d.fsm.num_coughs == 0
    d.step(10, a="cough", **hold)  # một đợt dài = 1 lần
    d.step(2, **hold)
    d.step(5, a="cough", **hold)
    r = d.fsm.finalize()
    assert r.num_coughs == 2 and DifficultyFlag.COUGH in r.difficulty_flags


def test_long_duration_flag(d: Driver, cfg: AppConfig) -> None:
    goto(d, S.DRINKING)
    r = d.fsm.finalize(t=d.fsm.start_t + cfg.difficulty.long_duration_sec + 1)
    assert DifficultyFlag.LONG_DURATION in r.difficulty_flags


# --------------------------------------------------------------------------- quan sát từ vector


def _vec(**vals) -> np.ndarray:
    v = np.zeros(NUM_INPUT_DIMS)
    v[NUM_FEATURES : NUM_FEATURES + 4] = vals.pop("masks", (1, 1, 1, 1))
    for k, x in vals.items():
        v[FEATURE_INDEX[k]] = x
    return v


def test_observation_from_vector_basic() -> None:
    o = observation_from_vector(
        _vec(pill_conf=0.8, pill_dist=0.5, hand_index_mouth_dist=0.9,
             hand_thumb_mouth_dist=0.7, hand_wrist_mouth_dist=1.2,
             pose_wrist_dx=0.3, pose_wrist_dy=0.4),
        t=1.0,
    )  # fmt: skip
    assert o.pill_conf == pytest.approx(0.8) and o.pill_dist == pytest.approx(0.5)
    assert o.hand_mouth_dist == pytest.approx(0.5)  # min(0.9, 0.7, 1.2, hypot(0.3, 0.4))
    assert o.cup_dist is None  # cup_conf = 0 -> khoảng cách vô nghĩa


def test_observation_without_face_has_no_distances() -> None:
    o = observation_from_vector(_vec(pill_conf=0.8, cup_conf=0.7, masks=(1, 0, 1, 1)), t=0.0)
    assert o.pill_conf == pytest.approx(0.8)
    assert o.pill_dist is None and o.cup_dist is None and o.hand_mouth_dist is None


def test_observation_without_yolo_has_zero_conf() -> None:
    o = observation_from_vector(_vec(masks=(0, 1, 1, 1)), t=0.0)
    assert o.pill_conf == 0 and o.pill_dist is None


def test_observation_rejects_bad_shapes() -> None:
    with pytest.raises(ValueError):
        observation_from_vector(np.zeros(5), t=0.0)
    with pytest.raises(ValueError):
        FSMObservation(t=0.0, action_probs=np.zeros(3))


# --------------------------------------------------------------------------- tính chất


def test_random_inputs_only_take_allowed_edges(cfg: AppConfig) -> None:
    rng = np.random.default_rng(0)
    for _ in range(30):
        fsm = MedicationFSM(cfg)
        t = 0.0
        for _ in range(600):
            probs = rng.dirichlet(np.ones(NUM_ACTIONS) * 0.3) if rng.random() < 0.7 else None
            fsm.step(
                FSMObservation(
                    t=t,
                    pill_conf=float(rng.random()),
                    pill_dist=float(rng.random() * 2) if rng.random() < 0.8 else None,
                    cup_conf=float(rng.random()),
                    cup_dist=float(rng.random() * 2) if rng.random() < 0.8 else None,
                    container_conf=float(rng.random()),
                    hand_mouth_dist=float(rng.random() * 2) if rng.random() < 0.8 else None,
                    action_probs=probs,
                )
            )
            t += float(rng.choice([0.05, 0.5, 3.0]))
        r = fsm.finalize()
        assert validate_sequence(r.visited) == []
        assert r.outcome in (Outcome.TAKEN, Outcome.MISSED, Outcome.SUSPECTED_NOT_SWALLOWED)
        assert r.reason


def test_run_fsm_on_clip_shape_check(cfg: AppConfig) -> None:
    with pytest.raises(ValueError):
        run_fsm_on_clip(np.zeros((5, NUM_FEATURES)), np.ones((5, 4)), 20.0, cfg, np.zeros((4, 8)))


# --------------------------------------------------------------------------- dữ liệu tổng hợp


def test_synthetic_scenarios_with_oracle_actions(cfg: AppConfig, synthetic_root) -> None:
    """Nhãn hành động thật thay cho TCN: FSM ra đúng kết luận cơ sở của từng kịch bản.

    DIFFICULTY_SWALLOWING (S5) là quyết định của mô hình cấp phiên; FSM kỳ vọng TAKEN.
    Đây là kiểm tra logic trên dữ liệu TỔNG HỢP, không phải số đo hiệu năng.
    """
    records = read_sessions_json(synthetic_root / cfg.data.sessions_file)
    wrong = []
    for r in records:
        clip = load_clip_npz(synthetic_root / cfg.data.clip_dir / f"{r.session_id}.npz")
        res = run_fsm_on_clip(
            clip.features, clip.masks, clip.fps, cfg, labels_to_onehot(clip.labels)
        )
        expected = Outcome.TAKEN if r.outcome == Outcome.DIFFICULTY_SWALLOWING else r.outcome
        if res.outcome != expected:
            wrong.append((r.session_id, res.outcome.value))
        assert validate_sequence(res.visited) == []
        if r.scenario == "S5":
            assert DifficultyFlag.COUGH in res.difficulty_flags
    assert len(wrong) <= len(records) // 20, wrong


# --------------------------------------------------------------------------- lý do + cờ theo đặc tả


@pytest.mark.parametrize("ended", ["timeout", "end_of_clip"])
def test_pill_gone_without_drink_flag_and_reason(cfg: AppConfig, ended: str) -> None:
    """Ví dụ trong đặc tả: thuốc biến mất mà không thấy uống nước."""
    d = Driver(cfg)
    goto(d, S.PILL_DISAPPEARED)
    if ended == "timeout":
        d.step(2, dt=cfg.fsm.timeouts_sec[S.PILL_DISAPPEARED] + 1)  # bước 2 vượt giới hạn
        r = d.fsm.result
    else:
        r = d.fsm.finalize()
    assert r is not None and r.outcome == Outcome.SUSPECTED_NOT_SWALLOWED
    assert OrderFlag.PILL_GONE_NO_DRINK in r.order_flags
    assert "không thấy uống nước" in r.reason and not r.sequence_valid


def test_pill_not_seen_gone_flag(d: Driver) -> None:
    goto(d, S.HAND_TO_MOUTH)
    r = d.fsm.finalize()
    assert r.outcome == Outcome.SUSPECTED_NOT_SWALLOWED
    assert OrderFlag.PILL_NOT_SEEN_GONE in r.order_flags and "không thấy biến mất" in r.reason


@pytest.mark.parametrize(
    "state,needle",
    [
        (S.IDLE, "không thấy cầm"),
        (S.PREPARING, "không thấy cầm"),
        (S.PILL_IN_HAND, "không đưa lên miệng"),
        (S.DRINKING, "đã uống nước"),
        (S.VERIFIED, "đã uống nước"),
    ],
    ids=lambda v: getattr(v, "value", v),
)
def test_reason_per_end_state(cfg: AppConfig, state: FSMState, needle: str) -> None:
    d = Driver(cfg)
    if state != S.IDLE:
        goto(d, state)
    assert needle in d.fsm.finalize().reason


def test_reason_for_spit_and_inferred_swallow(d: Driver, cfg: AppConfig) -> None:
    goto(d, S.SWALLOW_PHASE)
    d.step(2, dt=cfg.fsm.timeouts_sec[S.SWALLOW_PHASE] + 1)  # -> VERIFIED, nuốt suy ra
    assert d.fsm.state == S.VERIFIED
    assert "suy ra" in d.fsm.finalize().reason
    d2 = Driver(cfg)
    goto(d2, S.DRINKING)
    d2.step(5, a="spit_out", cup_conf=0.9, cup_dist=0.3)
    r = d2.fsm.finalize()
    assert r.outcome == Outcome.SUSPECTED_NOT_SWALLOWED and "nhổ" in r.reason
