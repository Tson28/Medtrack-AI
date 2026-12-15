"""Đặc trưng phiên, mô hình khó nuốt (GBM, logistic, luật), huấn luyện cấp phiên, CLI GĐ 4."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from medtrack.cli import app
from medtrack.config import AppConfig
from medtrack.data.annotations import load_clip_npz, read_sessions_json
from medtrack.eval.metrics import (
    binary_summary,
    classification_summary,
    confusion_matrix,
    roc_auc,
)
from medtrack.features.session_features import (
    NUM_SESSION_FEATURES,
    SESSION_FEATURE_NAMES,
    SESSION_INDEX,
    compute_session_features,
    runs,
)
from medtrack.features.spec import FEATURE_INDEX, NUM_FEATURES, NUM_MASKS
from medtrack.models.difficulty import (
    RuleModel,
    brier,
    load_model,
    make_model,
    permutation_importance,
    rule_flags,
    save_model,
    session_target,
)
from medtrack.schemas import ACTION_INDEX, DifficultyFlag

runner = CliRunner()
FPS = 20.0


def seq(*parts: tuple[str, float]) -> np.ndarray:
    """Chuỗi hành động từ (nhãn, giây)."""
    return np.concatenate([np.full(round(s * FPS), ACTION_INDEX[a]) for a, s in parts])


def blank(n: int) -> tuple[np.ndarray, np.ndarray]:
    return np.zeros((n, NUM_FEATURES)), np.ones((n, NUM_MASKS))


def feats_of(actions: np.ndarray, cfg: AppConfig, features=None, masks=None) -> dict[str, float]:
    f, m = blank(len(actions))
    f = f if features is None else features
    m = m if masks is None else masks
    v = compute_session_features(f, m, actions, FPS, cfg)
    return {k: float(v[i]) for k, i in SESSION_INDEX.items()}


# --------------------------------------------------------------------------- chỉ số


def test_confusion_and_macro_f1() -> None:
    s = classification_summary(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), ["a", "b", "c"])
    assert s["confusion"] == [[1, 1, 0], [0, 2, 0], [0, 0, 0]]
    pa, pb = s["per_class"][0], s["per_class"][1]
    assert pa["precision"] == 1 and pa["recall"] == 0.5
    assert pb["precision"] == pytest.approx(2 / 3) and pb["recall"] == 1
    assert s["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)  # lớp c không có mẫu: loại
    with pytest.raises(ValueError):
        confusion_matrix(np.array([0, 5]), np.array([0, 0]), 3)


def test_roc_auc_and_binary() -> None:
    assert roc_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])) == pytest.approx(0.75)
    assert roc_auc(np.array([0, 1]), np.array([0.5, 0.5])) == pytest.approx(0.5)  # hòa
    assert roc_auc(np.array([1, 1]), np.array([0.2, 0.3])) is None
    b = binary_summary(np.array([1, 0, 1, 0]), np.array([0.9, 0.6, 0.2, 0.1]), 0.5)
    assert (b["tp"], b["fp"], b["fn"], b["tn"]) == (1, 1, 1, 1)
    assert b["f1"] == pytest.approx(0.5)


# --------------------------------------------------------------------------- đặc trưng phiên


def test_runs_min_length() -> None:
    m = np.array([0, 1, 1, 0, 1, 0, 1, 1, 1], dtype=bool)
    assert runs(m) == [(1, 3), (4, 5), (6, 9)]
    assert runs(m, min_len=2) == [(1, 3), (6, 9)]
    assert runs(np.zeros(0, dtype=bool)) == []


def test_session_counts_and_durations(cfg: AppConfig) -> None:
    a = seq(("idle", 2), ("pick_pill", 1), ("pill_to_mouth", 1), ("drink_water", 2),
            ("cough", 1), ("drink_water", 1), ("swallow", 1), ("pill_to_mouth", 1),
            ("drink_water", 1), ("idle", 3))  # fmt: skip
    f = feats_of(a, cfg)
    assert f["num_sips"] == 3 and f["num_pill_to_mouth"] == 2 and f["num_retries"] == 1
    assert f["num_cough_events"] == 1 and f["spit_out_flag"] == 0
    assert f["duration_sec"] == pytest.approx(9.0)
    assert f["drink_sec_total"] == pytest.approx(4.0)
    # cuối pill_to_mouth đầu (giây 4) -> cuối hoạt động (giây 11)
    assert f["time_pill_in_mouth_to_end"] == pytest.approx(7.0)


def test_short_runs_are_ignored(cfg: AppConfig) -> None:
    """Rung 1 khung của dự đoán không được đếm là một ngụm."""
    a = seq(("idle", 2), ("drink_water", 2), ("idle", 2))
    a[5] = ACTION_INDEX["drink_water"]  # đoạn 1 khung (< min_run_sec)
    assert feats_of(a, cfg)["num_sips"] == 1


def test_idle_session_is_all_zero_counts(cfg: AppConfig) -> None:
    f = feats_of(seq(("idle", 10)), cfg)
    assert f["duration_sec"] == 0 and f["num_sips"] == 0 and f["time_pill_in_mouth_to_end"] == 0
    assert f["chewing_flag"] == 0 and f["num_head_tilts"] == 0


def test_chew_energy_window(cfg: AppConfig) -> None:
    a = seq(("pill_to_mouth", 1), ("idle", 3), ("drink_water", 1), ("idle", 2))
    feats, masks = blank(len(a))
    rng = np.random.default_rng(0)
    lo, hi = round(1 * FPS), round(4 * FPS)
    feats[lo:hi, FEATURE_INDEX["chin_vy"]] = rng.normal(0, 2.0, hi - lo)  # nhai
    f = feats_of(a, cfg, feats, masks)
    assert f["chin_energy_after_mouth"] > 1.0
    assert f["chewing_flag"] == 1 and f["jaw_motion_energy"] > 0.5


def test_face_missing_frames_excluded(cfg: AppConfig) -> None:
    a = seq(("idle", 2))
    feats, masks = blank(len(a))
    feats[:, FEATURE_INDEX["mar"]] = 0.2
    masks[:10, 1] = 0
    feats[:10, FEATURE_INDEX["mar"]] = 0.0
    f = feats_of(a, cfg, feats, masks)
    assert f["face_ok_rate"] == pytest.approx(0.75)


def test_session_features_shape_checks(cfg: AppConfig) -> None:
    f, m = blank(10)
    with pytest.raises(ValueError):
        compute_session_features(f, m, np.zeros(9, int), FPS, cfg)
    with pytest.raises(ValueError):
        compute_session_features(f[:, :5], m, np.zeros(10, int), FPS, cfg)


def test_synthetic_session_features_match_labels(cfg: AppConfig, synthetic_root) -> None:
    """Với nhãn thật, số ngụm/thời lượng trùng nhãn phiên do bộ sinh ghi."""
    for r in read_sessions_json(synthetic_root / cfg.data.sessions_file):
        clip = load_clip_npz(synthetic_root / cfg.data.clip_dir / f"{r.session_id}.npz")
        v = compute_session_features(clip.features, clip.masks, clip.labels, clip.fps, cfg)
        assert v.shape == (NUM_SESSION_FEATURES,) and np.isfinite(v).all()
        assert v[SESSION_INDEX["num_sips"]] == r.num_sips
        expected = r.time_to_complete_sec or 0.0
        assert v[SESSION_INDEX["duration_sec"]] == pytest.approx(expected, abs=1e-6)


# --------------------------------------------------------------------------- mô hình


def row(**vals: float) -> np.ndarray:
    x = np.zeros(NUM_SESSION_FEATURES)
    for k, v in vals.items():
        x[SESSION_INDEX[k]] = v
    return x


def test_rule_flags_thresholds(cfg: AppConfig) -> None:
    d = cfg.difficulty
    assert rule_flags(row(), d) == []
    assert rule_flags(row(num_sips=d.multiple_sips_min), d) == [DifficultyFlag.MULTIPLE_SIPS]
    assert rule_flags(row(num_sips=d.multiple_sips_min - 1), d) == []
    assert rule_flags(row(duration_sec=d.long_duration_sec), d) == []  # cần vượt hẳn
    assert rule_flags(row(duration_sec=d.long_duration_sec + 0.1), d) == [
        DifficultyFlag.LONG_DURATION
    ]
    assert rule_flags(
        row(num_cough_events=1, num_retries=1, chewing_flag=1, spit_out_flag=1), d
    ) == [
        DifficultyFlag.COUGH,
        DifficultyFlag.RETRY,
        DifficultyFlag.CHEWING,
        DifficultyFlag.SPIT_OUT,
    ]


def test_rule_model_spit_alone_is_not_difficulty(cfg: AppConfig) -> None:
    m = RuleModel(cfg.difficulty)
    p = m.predict_proba(np.stack([row(spit_out_flag=1), row(num_cough_events=1), row()]))
    assert p.tolist() == [0.0, 1.0, 0.0] and m.native_importance() is None


def _toy(n: int = 60, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, NUM_SESSION_FEATURES))
    y = (x[:, SESSION_INDEX["num_cough_events"]] > 0.3).astype(int)
    return x, y


@pytest.mark.parametrize("name", ["gbm", "logistic"])
def test_learned_models_find_signal(cfg: AppConfig, name: str) -> None:
    pytest.importorskip("lightgbm" if name == "gbm" else "sklearn")
    x, y = _toy()
    m = make_model(name, cfg).fit(x, y)
    xt, yt = _toy(seed=1)
    p = m.predict_proba(xt)
    assert p.shape == (len(xt),) and ((p >= 0) & (p <= 1)).all()
    assert roc_auc(yt, p) > 0.9
    imp = permutation_importance(m, xt, yt, n_repeats=5, seed=0)
    assert max(imp, key=lambda k: imp[k]["mean"]) == "num_cough_events"
    native = m.native_importance()
    assert native is not None and max(native, key=native.get) == "num_cough_events"


@pytest.mark.parametrize("name", ["gbm", "logistic"])
def test_learned_models_need_both_classes(cfg: AppConfig, name: str) -> None:
    pytest.importorskip("lightgbm" if name == "gbm" else "sklearn")
    with pytest.raises(ValueError, match="hai lớp"):
        make_model(name, cfg).fit(np.zeros((5, NUM_SESSION_FEATURES)), np.zeros(5, int))


def test_make_model_rejects_unknown(cfg: AppConfig) -> None:
    with pytest.raises(ValueError):
        make_model("svm", cfg)


def test_gbm_is_deterministic(cfg: AppConfig) -> None:
    pytest.importorskip("lightgbm")
    x, y = _toy()
    a = make_model("gbm", cfg).fit(x, y).predict_proba(x)
    b = make_model("gbm", cfg).fit(x, y).predict_proba(x)
    assert np.array_equal(a, b)


def test_save_load_model(tmp_path: Path, cfg: AppConfig) -> None:
    pytest.importorskip("sklearn")
    x, y = _toy()
    m = make_model("logistic", cfg).fit(x, y)
    save_model(tmp_path / "m.pkl", m, {"target": "outcome"})
    m2, meta = load_model(tmp_path / "m.pkl")
    assert np.allclose(m.predict_proba(x), m2.predict_proba(x)) and meta["target"] == "outcome"


def test_brier_and_targets(cfg: AppConfig, synthetic_root) -> None:
    assert brier(np.array([1, 0]), np.array([1.0, 0.0])) == 0
    recs = read_sessions_json(synthetic_root / cfg.data.sessions_file)
    pos = {r.scenario for r in recs if session_target(r, "outcome")}
    assert pos == {"S5"}
    assert {r.scenario for r in recs if session_target(r, "any_flag")} >= {"S4", "S5", "S6"}
    with pytest.raises(ValueError):
        session_target(recs[0], "bad")


# --------------------------------------------------------------------------- huấn luyện


def test_train_session_end_to_end(tmp_path: Path, cfg: AppConfig, synthetic_root) -> None:
    pytest.importorskip("lightgbm")
    pytest.importorskip("sklearn")
    from medtrack.train.train_session import ORACLE_WARNING, train_session
    from medtrack.train.train_tcn import SYNTHETIC_WARNING

    res = train_session(synthetic_root, tmp_path / "s", cfg, log=lambda s: None)
    out = res.out_dir
    for name in ("session_features.csv", "importance.csv", "metrics.json", "report.md",
                 "run_info.json", "models/gbm.pkl", "models/logistic.pkl", "models/rule.pkl"):  # fmt: skip
        assert (out / name).is_file(), name
    assert set(res.metrics) == {"gbm", "logistic", "rule"}
    for by_split in res.metrics.values():
        assert set(by_split) == {"train", "val"}  # test chỉ khi --final-test
    payload = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert payload["warning"] == SYNTHETIC_WARNING and payload["oracle_warning"] == ORACLE_WARNING
    report = (out / "report.md").read_text(encoding="utf-8")
    assert SYNTHETIC_WARNING in report and ORACLE_WARNING in report
    with (out / "importance.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3 * len(SESSION_FEATURE_NAMES)
    with (out / "session_features.csv").open(encoding="utf-8") as fh:
        splits = {r["split"] for r in csv.DictReader(fh)}
    assert splits == {"train", "val"}


def test_train_session_tcn_source(tmp_path: Path, cfg: AppConfig, synthetic_root) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("lightgbm")
    from medtrack.train.train_session import train_session
    from medtrack.train.train_tcn import train_tcn

    small = cfg.model_copy(deep=True)
    small.tcn = small.tcn.model_copy(update={"channels": 16, "norm_groups": 4})
    tr = train_tcn(synthetic_root, tmp_path / "t", small, max_epochs=1, log=lambda s: None)
    res = train_session(
        synthetic_root, tmp_path / "s", cfg, models=("rule",), action_source="tcn",
        tcn_checkpoint=tr.checkpoint, final_test=True, log=lambda s: None,
    )  # fmt: skip
    assert res.action_source == "tcn"
    assert {"val", "test", "hard_test"} <= set(res.metrics["rule"])


def test_train_session_argument_errors(tmp_path: Path, cfg: AppConfig, synthetic_root) -> None:
    from medtrack.train.train_session import train_session

    with pytest.raises(ValueError, match="tcn_checkpoint"):
        train_session(synthetic_root, tmp_path, cfg, action_source="tcn")
    with pytest.raises(ValueError, match="action_source"):
        train_session(synthetic_root, tmp_path, cfg, action_source="x")
    with pytest.raises(ValueError, match="không hợp lệ"):
        train_session(synthetic_root, tmp_path, cfg, models=("svm",))


# --------------------------------------------------------------------------- CLI


def test_cli_train_session(tmp_path: Path, synthetic_root) -> None:
    pytest.importorskip("lightgbm")
    pytest.importorskip("sklearn")
    out = tmp_path / "s"
    r = runner.invoke(app, ["train-session", str(synthetic_root), "--out", str(out)])
    assert r.exit_code == 0, r.output
    assert "DỮ LIỆU TỔNG HỢP" in r.output and "NHÃN THẬT" in r.output
    assert "F1 gbm val" in r.output and "F1 rule val" in r.output
    assert (out / "report.md").is_file()


def test_cli_train_tcn(tmp_path: Path, synthetic_root) -> None:
    pytest.importorskip("torch")
    out = tmp_path / "t"
    r = runner.invoke(
        app, ["train-tcn", str(synthetic_root), "--out", str(out), "--max-epochs", "1"]
    )
    assert r.exit_code == 0, r.output
    assert "DỮ LIỆU TỔNG HỢP" in r.output and "F1 val: macro-F1" in r.output
    assert (out / "best.pt").is_file()


def test_cli_train_errors_exit_2(tmp_path: Path) -> None:
    r = runner.invoke(app, ["train-session", str(tmp_path / "missing"), "--model", "rule"])
    assert r.exit_code == 2


# --------------------------------------------------------------------------- theo đặc tả


def test_spec_session_features_come_first() -> None:
    """Mục 6 của đặc tả: các đặc trưng phiên bắt buộc, đúng tên."""
    spec = ("num_sips", "time_pill_in_mouth_to_end", "num_head_tilts", "num_cough_events",
            "chewing_flag", "spit_out_flag", "num_retries", "mar_mean_swallow",
            "mar_max_swallow", "jaw_motion_energy")  # fmt: skip
    assert SESSION_FEATURE_NAMES[: len(spec)] == spec


def test_head_tilts_relative_to_session_median(cfg: AppConfig) -> None:
    a = seq(("idle", 6))
    feats, masks = blank(len(a))
    feats[:, FEATURE_INDEX["head_pitch"]] = 30.0  # độ lệch riêng của người: không phải ngả đầu
    feats[20:40, FEATURE_INDEX["head_pitch"]] = 30.0 - 20.0  # ngả 1
    feats[80:100, FEATURE_INDEX["head_pitch"]] = 30.0 + 20.0  # ngả 2 (dấu ngược: vẫn tính)
    feats[60:61, FEATURE_INDEX["head_pitch"]] = 0.0  # rung 1 khung: không tính
    assert feats_of(a, cfg, feats, masks)["num_head_tilts"] == 2


def test_mar_in_swallow_phase(cfg: AppConfig) -> None:
    a = seq(("idle", 1), ("swallow", 1), ("idle", 1))
    feats, masks = blank(len(a))
    feats[:, FEATURE_INDEX["mar"]] = 0.5  # MAR ngoài pha nuốt không được tính
    feats[20:40, FEATURE_INDEX["mar"]] = np.linspace(0.1, 0.3, 20)
    f = feats_of(a, cfg, feats, masks)
    assert f["mar_mean_swallow"] == pytest.approx(0.2) and f["mar_max_swallow"] == pytest.approx(
        0.3
    )


def test_synthetic_chewing_flag_matches_s7(cfg: AppConfig, synthetic_root) -> None:
    for r in read_sessions_json(synthetic_root / cfg.data.sessions_file):
        clip = load_clip_npz(synthetic_root / cfg.data.clip_dir / f"{r.session_id}.npz")
        v = compute_session_features(clip.features, clip.masks, clip.labels, clip.fps, cfg)
        assert bool(v[SESSION_INDEX["chewing_flag"]]) == (
            DifficultyFlag.CHEWING in r.difficulty_flags
        )


def test_gbm_sklearn_fallback(cfg: AppConfig) -> None:
    """Đặc tả: LightGBM, dự phòng sklearn GradientBoosting."""
    pytest.importorskip("sklearn")
    from medtrack.models.difficulty import GBMModel

    x, y = _toy()
    m = GBMModel(cfg.difficulty, seed=0, backend="sklearn").fit(x, y)
    assert m.backend == "sklearn"
    xt, yt = _toy(seed=1)
    assert roc_auc(yt, m.predict_proba(xt)) > 0.9
    native = m.native_importance()
    assert native is not None and max(native, key=native.get) == "num_cough_events"
    assert np.array_equal(
        m.predict_proba(xt),
        GBMModel(cfg.difficulty, seed=0, backend="sklearn").fit(x, y).predict_proba(xt),
    )


def test_gbm_falls_back_when_lightgbm_missing(cfg: AppConfig, monkeypatch) -> None:
    pytest.importorskip("sklearn")
    import builtins

    from medtrack.models.difficulty import GBMModel

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "lightgbm":
            raise ImportError("giả lập thiếu lightgbm")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert GBMModel(cfg.difficulty, seed=0).backend == "sklearn"
