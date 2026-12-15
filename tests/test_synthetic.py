from pathlib import Path

import numpy as np
import pytest

from medtrack.config import AppConfig
from medtrack.data.annotations import (
    group_by_clip,
    load_clip_npz,
    read_segments_csv,
    read_sessions_json,
    segments_to_frame_labels,
)
from medtrack.data.synthetic import (
    SCENARIOS,
    generate_dataset,
    generate_session,
    make_subject_profile,
)
from medtrack.features.spec import FEATURE_INDEX, NUM_FEATURES, NUM_MASKS, count_mask_violations
from medtrack.schemas import ACTION_INDEX, GROUND_TRUTH_OUTCOMES, DifficultyFlag, Outcome

F = DifficultyFlag


def _sessions(root: Path, cfg: AppConfig):
    return read_sessions_json(root / cfg.data.sessions_file)


def _by_scenario(root: Path, cfg: AppConfig):
    out: dict[str, list] = {}
    for r in _sessions(root, cfg):
        out.setdefault(r.scenario, []).append(r)
    return out


def test_all_scenarios_for_every_subject(synthetic_root, cfg):
    recs = _sessions(synthetic_root, cfg)
    assert len(recs) == 80
    assert set(SCENARIOS) == {f"S{i}" for i in range(1, 9)}
    for subj in {r.subject_id for r in recs}:
        assert {r.scenario for r in recs if r.subject_id == subj} == set(SCENARIOS)
    assert {r.outcome.value for r in recs} <= GROUND_TRUTH_OUTCOMES


def test_clip_arrays_are_well_formed(synthetic_root, cfg):
    for r in _sessions(synthetic_root, cfg):
        c = load_clip_npz(synthetic_root / cfg.data.clip_dir / f"{r.session_id}.npz")
        assert c.features.shape == (c.n_frames, NUM_FEATURES) and c.features.dtype == np.float32
        assert c.masks.shape == (c.n_frames, NUM_MASKS) and set(np.unique(c.masks)) <= {0, 1}
        assert np.isfinite(c.features).all()
        assert count_mask_violations(c.features, c.masks) == 0
        assert c.labels.min() >= 0 and c.labels.max() < 8
        assert c.fps == cfg.video.fps


def test_annotations_match_frame_labels(synthetic_root, cfg):
    by_clip = group_by_clip(read_segments_csv(synthetic_root / cfg.data.annotations_file))
    for clip_id, segs in by_clip.items():
        c = load_clip_npz(synthetic_root / cfg.data.clip_dir / f"{clip_id}.npz")
        assert segs[0].start_sec == 0
        assert segs[-1].end_sec == pytest.approx(c.duration_sec)
        assert np.array_equal(segments_to_frame_labels(segs, c.n_frames, c.fps), c.labels)


EXPECTED_FLAGS = {
    "S1": ("TAKEN", set()),
    "S2": ("MISSED", set()),
    "S3": ("SUSPECTED_NOT_SWALLOWED", set()),
    "S4": ("TAKEN", {F.MULTIPLE_SIPS, F.LONG_DURATION}),
    "S5": ("DIFFICULTY_SWALLOWING", {F.MULTIPLE_SIPS, F.COUGH, F.RETRY}),
    "S6": ("SUSPECTED_NOT_SWALLOWED", {F.SPIT_OUT}),
    "S7": ("TAKEN", {F.CHEWING}),
    "S8": ("TAKEN", set()),
}


@pytest.mark.parametrize("sid", list(EXPECTED_FLAGS))
def test_scenario_labels(synthetic_root, cfg, sid):
    outcome, flags = EXPECTED_FLAGS[sid]
    recs = _by_scenario(synthetic_root, cfg)[sid]
    assert len(recs) == 10
    for r in recs:
        assert r.outcome.value == outcome
        assert set(r.difficulty_flags) == flags


def test_scenario_specific_fields(synthetic_root, cfg):
    by = _by_scenario(synthetic_root, cfg)
    assert all(r.time_to_complete_sec is None and r.num_sips == 0 for r in by["S2"])
    assert all(r.num_sips == 0 for r in by["S3"])
    assert all(r.num_sips == 4 for r in by["S4"])
    assert all(not r.verified_by_mouth_check for r in by["S8"] + by["S2"] + by["S3"])
    assert all(r.verified_by_mouth_check for r in by["S1"] + by["S4"] + by["S5"])


def test_flags_are_consistent_with_config_thresholds(synthetic_root, cfg):
    d = cfg.difficulty
    for r in _sessions(synthetic_root, cfg):
        assert (F.MULTIPLE_SIPS in r.difficulty_flags) == (r.num_sips >= d.multiple_sips_min)
        long_ = r.time_to_complete_sec is not None and r.time_to_complete_sec > d.long_duration_sec
        assert (F.LONG_DURATION in r.difficulty_flags) == long_
        assert F.GRIMACE not in r.difficulty_flags  # không có tín hiệu trong đặc trưng


def _clip(root, cfg, r):
    return load_clip_npz(root / cfg.data.clip_dir / f"{r.session_id}.npz")


def test_s3_pill_disappears_without_drinking(synthetic_root, cfg):
    for r in _by_scenario(synthetic_root, cfg)["S3"]:
        c = _clip(synthetic_root, cfg, r)
        last_mouth = np.flatnonzero(c.labels == ACTION_INDEX["pill_to_mouth"])[-1]
        assert not np.isin(
            c.labels[last_mouth:], [ACTION_INDEX["drink_water"], ACTION_INDEX["swallow"]]
        ).any()
        assert (c.features[last_mouth + 15 :, FEATURE_INDEX["pill_conf"]] == 0).all()


def test_signals_carry_information(synthetic_root, cfg):
    """Cốc ở gần miệng khi uống; cằm chuyển động khi nuốt (nếu không thì dữ liệu vô dụng)."""
    ix = FEATURE_INDEX
    drink_d, idle_d, sw_std, idle_std = [], [], [], []
    for r in _by_scenario(synthetic_root, cfg)["S1"]:
        c = _clip(synthetic_root, cfg, r)
        ok = (c.features[:, ix["cup_conf"]] > 0) & (c.features[:, ix["cup_dist"]] > 0)
        drink_d.append(
            c.features[ok & (c.labels == ACTION_INDEX["drink_water"]), ix["cup_dist"]].mean()
        )
        idle_d.append(c.features[ok & (c.labels == ACTION_INDEX["idle"]), ix["cup_dist"]].mean())
        sw_std.append(c.features[c.labels == ACTION_INDEX["swallow"], ix["chin_vy"]].std())
        idle_std.append(c.features[c.labels == ACTION_INDEX["idle"], ix["chin_vy"]].std())
    assert np.mean(drink_d) < 0.5 * np.mean(idle_d)
    assert np.mean(sw_std) > 3 * np.mean(idle_std)


def test_s8_is_harder_than_s1(synthetic_root, cfg):
    def off(sid):
        by = _by_scenario(synthetic_root, cfg)[sid]
        return np.mean([(_clip(synthetic_root, cfg, r).masks[:, [1, 3]] == 0).mean() for r in by])

    assert off("S8") > 5 * off("S1")


def test_determinism_and_seed_sensitivity(cfg):
    prof = make_subject_profile(cfg, 0, 3)
    a = generate_session(cfg, prof, "S5", 0, seed=0, subj_idx=3)
    b = generate_session(cfg, prof, "S5", 0, seed=0, subj_idx=3)
    assert np.array_equal(a.clip.features, b.clip.features)
    assert np.array_equal(a.clip.labels, b.clip.labels)
    assert a.record == b.record
    c = generate_session(cfg, prof, "S5", 0, seed=1, subj_idx=3)
    d = generate_session(cfg, prof, "S5", 1, seed=0, subj_idx=3)
    assert a.clip.features.shape != c.clip.features.shape or not np.array_equal(
        a.clip.features, c.clip.features
    )
    assert a.clip.features.shape != d.clip.features.shape or not np.array_equal(
        a.clip.features, d.clip.features
    )


def test_subject_data_does_not_depend_on_number_of_subjects(cfg, synthetic_root, tmp_path):
    generate_dataset(cfg, tmp_path, n_subjects=3, seed=0)
    name = "subj_002_S4_00.npz"
    small = load_clip_npz(tmp_path / cfg.data.clip_dir / name)
    big = load_clip_npz(synthetic_root / cfg.data.clip_dir / name)
    assert np.array_equal(small.features, big.features)


def test_unknown_scenario_raises(cfg):
    with pytest.raises(KeyError):
        generate_session(cfg, make_subject_profile(cfg, 0, 0), "S9", 0, 0, 0)


def test_outcome_space(cfg):
    assert Outcome.NEEDS_REVIEW.value not in GROUND_TRUTH_OUTCOMES
