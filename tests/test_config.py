import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from medtrack.config import (
    ConfigError,
    FSMConfig,
    apply_ablation,
    deep_merge,
    default_config_dir,
    load_ablation,
    load_config,
)
from medtrack.schemas import FSMState


def test_default_loads_with_derived_values(cfg):
    assert cfg.window_sec == pytest.approx(2.5)
    assert cfg.stride_sec == pytest.approx(0.5)
    assert cfg.hold_frames == 10
    assert cfg.tcn.num_classes == 8
    assert cfg.tcn.dilations == [1, 2, 4, 8]


def test_fsm_and_fusion_are_merged(cfg):
    assert set(cfg.fsm.timeouts_sec) == set(FSMState) - {FSMState.IDLE}
    assert cfg.fusion.smoothing.k_consecutive >= 1
    assert 0 <= cfg.fusion.lam <= 1


def test_privacy_defaults(cfg):
    assert cfg.privacy.save_raw_video is False
    assert cfg.vlm.enabled is False
    assert cfg.vlm.blur_faces is True


def test_unknown_keys_rejected():
    with pytest.raises(ValidationError):
        load_config(overrides={"yolo": {"conf_typo": 1}})


def test_api_key_cannot_live_in_config():
    with pytest.raises(ValidationError):
        load_config(overrides={"vlm": {"api_key": "sk-secret"}})


def test_deep_merge_keeps_siblings_and_does_not_mutate():
    base = {"a": {"x": 1, "y": 2}, "b": 3}
    out = deep_merge(base, {"a": {"x": 9}})
    assert out == {"a": {"x": 9, "y": 2}, "b": 3}
    assert base["a"]["x"] == 1


@pytest.mark.parametrize(
    "overrides",
    [
        {"windowing": {"size_frames": 10, "stride_frames": 20}},
        {"data": {"split": {"train": 0.5, "val": 0.2, "test": 0.2}}},
        {"tcn": {"dilations": [1, 2, 4]}},
        {"tcn": {"channels": 60, "norm_groups": 8}},
        {"fsm": {"thresholds": {"pill_present_conf": 0.2, "pill_absent_conf": 0.5}}},
        {"fsm": {"timeouts_sec": {"PREPARING": -1.0}}},
        {"fusion": {"lam": 1.5}},
        {"video": {"fps": 0}},
        {"schedule": {"windows": [{"name": "x", "time": "25:00", "tolerance_min": 5}]}},
    ],
)
def test_invalid_values_rejected(overrides):
    with pytest.raises(ValidationError):
        load_config(overrides=overrides)


def test_default_yaml_must_not_contain_fsm(tmp_path: Path):
    d = tmp_path / "configs"
    shutil.copytree(default_config_dir(), d)
    with (d / "default.yaml").open("a", encoding="utf-8") as fh:
        fh.write("\nfsm: {}\n")
    with pytest.raises(ConfigError):
        load_config(d)


def test_missing_config_dir_raises(tmp_path: Path):
    with pytest.raises(ConfigError):
        load_config(tmp_path)


def test_env_var_selects_config_dir(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("MEDTRACK_CONFIG_DIR", str(tmp_path))
    assert default_config_dir() == tmp_path


EXPECTED = {
    "A": (True, False, False, "off", "rule"),
    "B": (True, True, False, "off", "rule"),
    "C": (True, True, True, "off", "rule"),
    "D": (True, True, True, "selective", "rule"),
    "E": (False, False, False, "full_clip", "rule"),
    "F": (True, True, True, "off", "gbm"),
}


@pytest.mark.parametrize("name", list(EXPECTED))
def test_ablation_configs(cfg, name):
    ab = load_ablation(name)
    m = ab.modules
    assert ab.name == name
    assert (m.yolo, m.mediapipe, m.tcn, m.vlm, m.difficulty) == EXPECTED[name]
    applied = apply_ablation(cfg, ab)
    assert applied.difficulty.model == m.difficulty
    assert applied.vlm.enabled == (m.vlm != "off")
    assert cfg.difficulty.model == "gbm"  # bản gốc không bị đổi


def test_fsm_timeouts_must_cover_every_non_idle_state():
    with pytest.raises(ValidationError):
        FSMConfig(timeouts_sec={FSMState.PREPARING: 5.0})
    with pytest.raises(ValidationError):  # IDLE không có timeout
        FSMConfig(timeouts_sec=dict.fromkeys(FSMState, 5.0))
