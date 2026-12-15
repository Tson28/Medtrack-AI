"""Decision gate (gộp + làm mượt, stacking, margin, conflict, VLM, NEEDS_REVIEW) và khung then chốt."""

from __future__ import annotations

import numpy as np
import pytest

from medtrack.config import AppConfig, SmoothingConfig, VLMKeyframesConfig
from medtrack.data.annotations import load_clip_npz, read_sessions_json
from medtrack.fsm.state_machine import FSMResult, OrderFlag, labels_to_onehot, run_fsm_on_clip
from medtrack.fusion.decision_gate import (
    GATE_OUTCOMES,
    N_STACK,
    OUTCOME_POS,
    STACK_FEATURE_NAMES,
    DecisionGate,
    GateInputs,
    GateParams,
    StackingModel,
    implied_outcome,
    median_filter,
    merge_flags,
    pool_actions,
    vlm_to_distribution,
)
from medtrack.fusion.keyframes import select_keyframes
from medtrack.schemas import ACTION_INDEX, NUM_ACTIONS, DifficultyFlag, FSMState, Outcome, VLMResult


def fsm_result(
    outcome: Outcome = Outcome.TAKEN,
    order: list[OrderFlag] | None = None,
    flags: list[DifficultyFlag] | None = None,
) -> FSMResult:
    return FSMResult(
        outcome=outcome, ended_by="end_of_clip", end_t=10.0, final_state=FSMState.VERIFIED,
        transitions=[], timeouts=[], difficulty_flags=flags or [], order_flags=order or [],
        num_sips=1, num_mouth_approaches=1, num_coughs=0, verified_by_mouth_check=False,
        time_to_complete_sec=8.0, reason="test",
    )  # fmt: skip


def onehot_seq(*parts: tuple[str, int]) -> np.ndarray:
    return np.concatenate([np.tile(np.eye(NUM_ACTIONS)[ACTION_INDEX[a]], (n, 1)) for a, n in parts])


def vlm(**kw) -> VLMResult:
    base = dict(pill_taken=True, water_drunk=True, difficulty_signs=[], confidence=0.9, reason="x")
    base.update(kw)
    return VLMResult(**base)


# --------------------------------------------------------------------------- gộp


def test_median_filter() -> None:
    x = np.array([[0.0], [0.0], [1.0], [0.0], [0.0]])
    assert median_filter(x, 3)[:, 0].tolist() == [0, 0, 0, 0, 0]  # gai đơn bị loại
    assert np.array_equal(median_filter(x, 1), x)
    assert median_filter(np.zeros((0, 3)), 5).shape == (0, 3)


def test_pool_median_requires_k_consecutive() -> None:
    sm = SmoothingConfig(method="median", median_window=1, k_consecutive=3)
    p = onehot_seq(("idle", 5), ("cough", 2), ("idle", 3), ("drink_water", 3), ("idle", 2))
    pooled = pool_actions(p, sm)
    assert pooled[ACTION_INDEX["drink_water"]] == 1.0  # giữ 3 cửa sổ
    assert pooled[ACTION_INDEX["cough"]] == 0.0  # chỉ 2 cửa sổ < k
    assert pool_actions(p, sm, k=2)[ACTION_INDEX["cough"]] == 1.0


def test_pool_hysteresis() -> None:
    sm = SmoothingConfig(
        method="hysteresis", hysteresis_high=0.6, hysteresis_low=0.4, k_consecutive=3
    )
    p = np.zeros((8, NUM_ACTIONS))
    c = ACTION_INDEX["swallow"]
    p[:, c] = [0.1, 0.7, 0.5, 0.45, 0.3, 0.7, 0.2, 0.1]  # bật 3 cửa sổ (0.7, 0.5, 0.45) rồi tắt
    assert pool_actions(p, sm)[c] == pytest.approx((0.7 + 0.5 + 0.45) / 3)
    p[:, c] = [0.1, 0.7, 0.3, 0.7, 0.3, 0.7, 0.3, 0.1]  # không đoạn nào đủ 3
    assert pool_actions(p, sm)[c] == 0.0


def test_pool_empty_and_short() -> None:
    sm = SmoothingConfig(k_consecutive=5, median_window=1)
    assert pool_actions(None, sm).sum() == 0
    assert pool_actions(np.zeros((0, NUM_ACTIONS)), sm).sum() == 0
    assert pool_actions(onehot_seq(("drink_water", 2)), sm)[ACTION_INDEX["drink_water"]] == 1.0


@pytest.mark.parametrize(
    "present,expected",
    [
        ([], Outcome.MISSED),
        (["pill_to_mouth"], Outcome.SUSPECTED_NOT_SWALLOWED),
        (["pill_to_mouth", "drink_water"], Outcome.TAKEN),
        (["pill_to_mouth", "drink_water", "spit_out"], Outcome.SUSPECTED_NOT_SWALLOWED),
    ],
)
def test_implied_outcome(present: list[str], expected: Outcome) -> None:
    pooled = np.zeros(NUM_ACTIONS)
    for a in present:
        pooled[ACTION_INDEX[a]] = 0.9
    assert implied_outcome(pooled, 0.5) == expected


# --------------------------------------------------------------------------- stacking


def x_for(fsm: Outcome, p_sess: float, act: dict[str, float] | None = None) -> np.ndarray:
    x = np.zeros(N_STACK)
    x[OUTCOME_POS[fsm]] = 1.0
    for a, v in (act or {}).items():
        x[STACK_FEATURE_NAMES.index(f"act={a}")] = v
    x[-1] = p_sess
    return x


@pytest.mark.parametrize(
    "fsm,p_sess,expected",
    [
        (Outcome.TAKEN, 0.0, Outcome.TAKEN),
        (Outcome.TAKEN, 1.0, Outcome.DIFFICULTY_SWALLOWING),
        (Outcome.MISSED, 1.0, Outcome.MISSED),
        (Outcome.SUSPECTED_NOT_SWALLOWED, 1.0, Outcome.SUSPECTED_NOT_SWALLOWED),
    ],
)
def test_prior_stacking(fsm: Outcome, p_sess: float, expected: Outcome) -> None:
    p = StackingModel.prior().predict_proba(x_for(fsm, p_sess))[0]
    assert GATE_OUTCOMES[int(p.argmax())] == expected and p.sum() == pytest.approx(1.0)


def test_stacking_fit_learns_and_roundtrips(cfg: AppConfig) -> None:
    rng = np.random.default_rng(0)
    xs, ys = [], []
    for _ in range(40):
        for fsm in (Outcome.TAKEN, Outcome.MISSED, Outcome.SUSPECTED_NOT_SWALLOWED):
            ps = rng.random()
            y = Outcome.DIFFICULTY_SWALLOWING if (fsm == Outcome.TAKEN and ps > 0.5) else fsm
            xs.append(x_for(fsm, ps))
            ys.append(OUTCOME_POS[y])
    x, y = np.array(xs), np.array(ys)
    m = StackingModel.fit(x, y, cfg.fusion.stacking)
    assert m.fitted and (m.predict_proba(x).argmax(1) == y).mean() > 0.95
    m2 = StackingModel.from_dict(m.to_dict())
    assert np.allclose(m.predict_proba(x), m2.predict_proba(x))
    with pytest.raises(ValueError):
        StackingModel.fit(x, np.zeros(len(x), int), cfg.fusion.stacking)
    bad = m.to_dict()
    bad["features"] = bad["features"][:-2]
    with pytest.raises(ValueError):
        StackingModel.from_dict(bad)


# --------------------------------------------------------------------------- VLM -> phân phối


@pytest.mark.parametrize(
    "kw,expected",
    [
        (dict(), Outcome.TAKEN),
        (dict(pill_taken=False), Outcome.MISSED),
        (dict(water_drunk=False), Outcome.SUSPECTED_NOT_SWALLOWED),
        (dict(difficulty_signs=["cough"]), Outcome.DIFFICULTY_SWALLOWING),
        (dict(difficulty_signs=["grimace"]), Outcome.DIFFICULTY_SWALLOWING),
        (dict(difficulty_signs=["spit_out"]), Outcome.SUSPECTED_NOT_SWALLOWED),
    ],
)
def test_vlm_to_distribution(kw: dict, expected: Outcome) -> None:
    p = vlm_to_distribution(vlm(**kw))
    assert GATE_OUTCOMES[int(p.argmax())] == expected
    assert p.sum() == pytest.approx(1.0) and p.max() == pytest.approx(0.9)


# --------------------------------------------------------------------------- gate


def gate(cfg: AppConfig, tau: float = 0.2, lam: float = 0.6, k: int = 1) -> DecisionGate:
    return DecisionGate(cfg, None, GateParams(tau, lam, k))


TAKEN_SEQ = onehot_seq(("pick_pill", 3), ("pill_to_mouth", 3), ("drink_water", 3), ("idle", 3))


def test_confident_case_does_not_call_vlm(cfg: AppConfig) -> None:
    g = gate(cfg)
    calls = []
    d = g.decide(GateInputs(fsm_result(), TAKEN_SEQ, 0.0), lambda p: calls.append(p) or vlm())
    assert d.outcome == Outcome.TAKEN and not d.used_vlm and calls == [] and not d.triggers
    assert sum(d.probabilities.values()) == pytest.approx(1.0)
    assert set(d.probabilities) == set(GATE_OUTCOMES)


def test_low_margin_triggers_vlm(cfg: AppConfig) -> None:
    d = gate(cfg, tau=1.0).decide(GateInputs(fsm_result(), TAKEN_SEQ, 0.0), lambda p: vlm())
    assert "low_margin" in d.triggers and d.used_vlm


def test_conflict_triggers_vlm(cfg: AppConfig) -> None:
    seq = onehot_seq(("idle", 10))  # TCN: không đưa thuốc lên miệng -> ngụ ý MISSED
    prep = gate(cfg).prepare(GateInputs(fsm_result(Outcome.TAKEN), seq, 0.0))
    assert prep.conflict and prep.implied == Outcome.MISSED and "conflict" in prep.triggers


def test_pill_vanish_no_water_triggers_vlm(cfg: AppConfig) -> None:
    fsm = fsm_result(Outcome.SUSPECTED_NOT_SWALLOWED, order=[OrderFlag.PILL_GONE_NO_DRINK])
    prep = gate(cfg).prepare(GateInputs(fsm, None, 0.0))
    assert prep.triggers == ["pill_vanish_no_water"] and not prep.conflict


def test_no_tcn_means_no_conflict(cfg: AppConfig) -> None:
    prep = gate(cfg).prepare(GateInputs(fsm_result(), None, 0.0))
    assert prep.pooled is None and prep.implied is None and not prep.conflict


def test_triggers_can_be_disabled(cfg: AppConfig) -> None:
    c = cfg.model_copy(deep=True)
    c.fusion.vlm_trigger.on_low_margin = False
    c.fusion.vlm_trigger.on_conflict = False
    c.fusion.vlm_trigger.on_pill_vanish_no_water = False
    fsm = fsm_result(Outcome.SUSPECTED_NOT_SWALLOWED, order=[OrderFlag.PILL_GONE_NO_DRINK])
    assert (
        not DecisionGate(c, None, GateParams(1.0, 0.6, 1))
        .prepare(GateInputs(fsm, onehot_seq(("idle", 5)), 0.0))
        .wants_vlm
    )


def test_vlm_mixing_formula(cfg: AppConfig) -> None:
    g = gate(cfg, tau=1.0, lam=0.25)
    prep = g.prepare(GateInputs(fsm_result(), TAKEN_SEQ, 0.0))
    v = vlm(confidence=0.8)
    d = g.finalize(prep, v)
    expected = 0.25 * prep.p_loc + 0.75 * vlm_to_distribution(v)
    assert np.allclose([d.probabilities[o] for o in GATE_OUTCOMES], expected / expected.sum())


def test_strong_vlm_conflict_gives_needs_review(cfg: AppConfig) -> None:
    g = gate(cfg, tau=1.0)
    prep = g.prepare(GateInputs(fsm_result(), TAKEN_SEQ, 0.0))
    d = g.finalize(prep, vlm(pill_taken=False, confidence=0.95))  # VLM: MISSED
    assert d.outcome == Outcome.NEEDS_REVIEW and d.needs_review and "xem xét" in d.reason


def test_weak_vlm_disagreement_is_mixed_not_review(cfg: AppConfig) -> None:
    g = gate(cfg, tau=1.0)
    prep = g.prepare(GateInputs(fsm_result(), TAKEN_SEQ, 0.0))
    d = g.finalize(prep, vlm(pill_taken=False, confidence=0.3))  # gần đều: L1 nhỏ
    assert not d.needs_review and d.outcome == Outcome.TAKEN


def test_vlm_failure_falls_back_to_p_loc(cfg: AppConfig) -> None:
    g = gate(cfg, tau=1.0)
    d = g.decide(GateInputs(fsm_result(), TAKEN_SEQ, 0.0), lambda p: None)
    assert not d.used_vlm and d.p_vlm is None
    assert np.allclose([d.probabilities[o] for o in GATE_OUTCOMES], d.p_loc)
    assert "không có kết quả" in d.reason


def test_flags_are_merged(cfg: AppConfig) -> None:
    g = gate(cfg, tau=1.0)
    fsm = fsm_result(flags=[DifficultyFlag.COUGH])
    d = g.decide(
        GateInputs(fsm, TAKEN_SEQ, 0.0, [DifficultyFlag.CHEWING, DifficultyFlag.COUGH]),
        lambda p: vlm(difficulty_signs=["grimace"], confidence=0.4),
    )
    assert d.difficulty_flags == [
        DifficultyFlag.COUGH,
        DifficultyFlag.GRIMACE,
        DifficultyFlag.CHEWING,
    ]
    assert merge_flags([], []) == []


def test_gate_rejects_unknown_fsm_outcome(cfg: AppConfig) -> None:
    with pytest.raises(ValueError):
        gate(cfg).prepare(GateInputs(fsm_result(Outcome.NEEDS_REVIEW), None, 0.0))


# --------------------------------------------------------------------------- khung then chốt


def _fsm_for(cfg: AppConfig, root, scenario: str):
    r = next(r for r in read_sessions_json(root / cfg.data.sessions_file) if r.scenario == scenario)
    clip = load_clip_npz(root / cfg.data.clip_dir / f"{r.session_id}.npz")
    return clip, run_fsm_on_clip(
        clip.features, clip.masks, clip.fps, cfg, labels_to_onehot(clip.labels)
    )


def test_keyframes_follow_events(cfg: AppConfig, synthetic_root) -> None:
    clip, fsm = _fsm_for(cfg, synthetic_root, "S1")
    kcfg = cfg.vlm.keyframes
    kfs = select_keyframes(fsm, clip.n_frames, clip.fps, kcfg)
    kinds = [k.kind for k in kfs]
    assert kcfg.min_frames <= len(kfs) <= kcfg.max_frames
    assert {"pill_leaves_hand", "cup_near_mouth", "swallow_phase", "session_end"} <= set(kinds)
    idx = [k.frame_idx for k in kfs]
    assert idx == sorted(idx) and len(set(idx)) == len(idx)
    assert all(0 <= i < clip.n_frames for i in idx)
    t_gone = next(t.t for t in fsm.transitions if t.dst == FSMState.PILL_DISAPPEARED)
    assert next(k for k in kfs if k.kind == "pill_leaves_hand").timestamp_sec == pytest.approx(
        t_gone, abs=1 / clip.fps
    )


def test_keyframes_fill_for_missed_session(cfg: AppConfig, synthetic_root) -> None:
    clip, fsm = _fsm_for(cfg, synthetic_root, "S2")
    kfs = select_keyframes(fsm, clip.n_frames, clip.fps, cfg.vlm.keyframes)
    assert len(kfs) >= cfg.vlm.keyframes.min_frames
    assert any(k.kind == "gap_fill" for k in kfs) and any(k.kind == "session_end" for k in kfs)


def test_keyframes_respect_max_and_empty(cfg: AppConfig, synthetic_root) -> None:
    clip, fsm = _fsm_for(cfg, synthetic_root, "S4")
    kcfg = VLMKeyframesConfig(min_frames=2, max_frames=3)
    assert len(select_keyframes(fsm, clip.n_frames, clip.fps, kcfg)) == 3
    assert select_keyframes(fsm, 0, clip.fps, kcfg) == []
